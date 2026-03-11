"""
EyeGuard configuration — TOML-based config with live thread-safe access.
"""

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import constants as C
from .utils import get_config_dir

logger = logging.getLogger("eyeguard.config")

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Dataclass holding all settings
# ---------------------------------------------------------------------------

@dataclass
class CameraConfig:
    device_id: int = C.DEFAULT_CAMERA_DEVICE
    fps: int = C.DEFAULT_FPS
    resolution: tuple[int, int] = C.DEFAULT_RESOLUTION


@dataclass
class DetectionConfig:
    ear_threshold: float = C.DEFAULT_EAR_THRESHOLD
    ipr_x_range: tuple[float, float] = (C.DEFAULT_IPR_X_MIN, C.DEFAULT_IPR_X_MAX)
    ipr_y_range: tuple[float, float] = (C.DEFAULT_IPR_Y_MIN, C.DEFAULT_IPR_Y_MAX)
    head_yaw_max: float = C.DEFAULT_HEAD_YAW_MAX
    head_pitch_max: float = C.DEFAULT_HEAD_PITCH_MAX


@dataclass
class TimingConfig:
    unfocused_timeout: float = C.DEFAULT_UNFOCUSED_TIMEOUT
    eyes_closed_timeout: float = C.DEFAULT_EYES_CLOSED_TIMEOUT
    no_face_timeout: float = C.DEFAULT_NO_FACE_TIMEOUT
    alarm_cooldown: float = C.DEFAULT_ALARM_COOLDOWN
    escalation_timeout: float = C.DEFAULT_ESCALATION_TIMEOUT


@dataclass
class AlarmConfig:
    sound_file: str = "alarm_default.wav"
    volume: float = C.DEFAULT_ALARM_VOLUME
    escalated_sound_file: str = "alarm_escalated.wav"


@dataclass
class UIConfig:
    start_minimized: bool = True
    hotkey_pause: str = "Ctrl+Alt+P"
    multi_monitor_mode: bool = False


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    alarm: AlarmConfig = field(default_factory=AlarmConfig)
    ui: UIConfig = field(default_factory=UIConfig)


# ---------------------------------------------------------------------------
# Thread-safe live config
# ---------------------------------------------------------------------------

class LiveConfig:
    """Thread-safe wrapper around AppConfig allowing runtime updates."""

    def __init__(self, config: Optional[AppConfig] = None):
        self._config = config or AppConfig()
        self._lock = threading.RLock()

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    def update(self, **section_kwargs: dict) -> None:
        """Update one or more config sections.

        Example::

            live.update(timing={"unfocused_timeout": 5.0})
        """
        with self._lock:
            for section, values in section_kwargs.items():
                obj = getattr(self._config, section, None)
                if obj is None:
                    logger.warning("Unknown config section: %s", section)
                    continue
                for key, val in values.items():
                    if hasattr(obj, key):
                        setattr(obj, key, val)
                    else:
                        logger.warning("Unknown key %s.%s", section, key)

    # Convenience shortcuts
    @property
    def camera(self) -> CameraConfig:
        return self._config.camera

    @property
    def detection(self) -> DetectionConfig:
        return self._config.detection

    @property
    def timing(self) -> TimingConfig:
        return self._config.timing

    @property
    def alarm(self) -> AlarmConfig:
        return self._config.alarm

    @property
    def ui(self) -> UIConfig:
        return self._config.ui


# ---------------------------------------------------------------------------
# TOML I/O
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_TOML = """\
[camera]
device_id = 1
fps = 15
resolution = [640, 480]

[detection]
ear_threshold = 0.21
ipr_x_range = [0.35, 0.65]
ipr_y_range = [0.30, 0.70]
head_yaw_max = 30.0
head_pitch_max = 25.0

[timing]
unfocused_timeout = 3.0
eyes_closed_timeout = 2.0
no_face_timeout = 5.0
alarm_cooldown = 10.0
escalation_timeout = 15.0

[alarm]
sound_file = "alarm_default.wav"
volume = 0.8
escalated_sound_file = "alarm_escalated.wav"

[ui]
start_minimized = true
hotkey_pause = "Ctrl+Alt+P"
multi_monitor_mode = false
"""


def _config_path() -> Path:
    return get_config_dir() / "config.toml"


def load_config() -> LiveConfig:
    """Load configuration from TOML file, falling back to defaults."""
    path = _config_path()
    cfg = AppConfig()

    if not path.exists():
        # Write default config for the user to edit
        try:
            path.write_text(_DEFAULT_CONFIG_TOML)
            logger.info("Created default config at %s", path)
        except OSError as exc:
            logger.warning("Cannot write default config: %s", exc)
        return LiveConfig(cfg)

    if tomllib is None:
        logger.warning("No TOML parser available; using defaults")
        return LiveConfig(cfg)

    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except Exception as exc:
        logger.error("Failed to parse config: %s — using defaults", exc)
        return LiveConfig(cfg)

    # Populate dataclasses from parsed TOML
    _apply_section(cfg.camera, data.get("camera", {}), "camera")
    _apply_section(cfg.detection, data.get("detection", {}), "detection")
    _apply_section(cfg.timing, data.get("timing", {}), "timing")
    _apply_section(cfg.alarm, data.get("alarm", {}), "alarm")
    _apply_section(cfg.ui, data.get("ui", {}), "ui")

    # Convert list fields to tuples where needed
    if isinstance(cfg.camera.resolution, list):
        cfg.camera.resolution = tuple(cfg.camera.resolution)
    for attr in ("ipr_x_range", "ipr_y_range"):
        val = getattr(cfg.detection, attr)
        if isinstance(val, list):
            setattr(cfg.detection, attr, tuple(val))

    logger.info("Loaded config from %s", path)
    return LiveConfig(cfg)


def save_config(live: LiveConfig) -> None:
    """Save current config back to TOML file."""
    cfg = live.config
    path = _config_path()

    lines = [
        "[camera]",
        f"device_id = {cfg.camera.device_id}",
        f"fps = {cfg.camera.fps}",
        f"resolution = [{cfg.camera.resolution[0]}, {cfg.camera.resolution[1]}]",
        "",
        "[detection]",
        f"ear_threshold = {cfg.detection.ear_threshold}",
        f"ipr_x_range = [{cfg.detection.ipr_x_range[0]}, {cfg.detection.ipr_x_range[1]}]",
        f"ipr_y_range = [{cfg.detection.ipr_y_range[0]}, {cfg.detection.ipr_y_range[1]}]",
        f"head_yaw_max = {cfg.detection.head_yaw_max}",
        f"head_pitch_max = {cfg.detection.head_pitch_max}",
        "",
        "[timing]",
        f"unfocused_timeout = {cfg.timing.unfocused_timeout}",
        f"eyes_closed_timeout = {cfg.timing.eyes_closed_timeout}",
        f"no_face_timeout = {cfg.timing.no_face_timeout}",
        f"alarm_cooldown = {cfg.timing.alarm_cooldown}",
        f"escalation_timeout = {cfg.timing.escalation_timeout}",
        "",
        "[alarm]",
        f'sound_file = "{cfg.alarm.sound_file}"',
        f"volume = {cfg.alarm.volume}",
        f'escalated_sound_file = "{cfg.alarm.escalated_sound_file}"',
        "",
        "[ui]",
        f"start_minimized = {'true' if cfg.ui.start_minimized else 'false'}",
        f'hotkey_pause = "{cfg.ui.hotkey_pause}"',
        f"multi_monitor_mode = {'true' if cfg.ui.multi_monitor_mode else 'false'}",
        "",
    ]

    try:
        path.write_text("\n".join(lines))
        logger.info("Saved config to %s", path)
    except OSError as exc:
        logger.error("Failed to save config: %s", exc)


def _apply_section(obj, data: dict, section_name: str) -> None:
    """Apply TOML dict values to a dataclass instance."""
    for key, val in data.items():
        if hasattr(obj, key):
            setattr(obj, key, val)
        else:
            logger.warning("Unknown config key [%s].%s", section_name, key)
