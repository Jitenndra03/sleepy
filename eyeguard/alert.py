"""
EyeGuard alert — Alarm audio playback with cooldown, volume, and escalation.

Uses subprocess (pw-play / aplay) for safe audio playback that can be
cancelled without segfaults. Falls back to system bell if no player found.
"""

import logging
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from .config import LiveConfig
from .utils import get_resource_path

logger = logging.getLogger("eyeguard.alert")


def _find_audio_player() -> Optional[list[str]]:
    """Find a command-line WAV player available on this system."""
    for cmd in ("pw-play", "paplay", "aplay"):
        if shutil.which(cmd):
            return [cmd]
    return None


_AUDIO_PLAYER = _find_audio_player()


def _write_scaled_wav(src: Path, dest: Path, volume: float) -> bool:
    """Read a WAV, scale samples by volume, write to dest. Returns True on success."""
    volume = max(0.0, min(1.0, volume))
    try:
        with wave.open(str(src), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception as exc:
        logger.error("Failed to read WAV %s: %s", src, exc)
        return False

    dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
    dtype = dtype_map.get(sample_width)
    if dtype is None:
        logger.error("Unsupported sample width %d in %s", sample_width, src)
        return False

    samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    samples *= volume
    scaled = samples.clip(np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)

    try:
        with wave.open(str(dest), "wb") as out:
            out.setnchannels(n_channels)
            out.setsampwidth(sample_width)
            out.setframerate(framerate)
            out.writeframes(scaled.tobytes())
    except Exception as exc:
        logger.error("Failed to write scaled WAV %s: %s", dest, exc)
        return False

    return True


class AlertManager:
    """Manages alarm playback with cooldown timer and escalation.

    Uses subprocess for audio playback (safe to kill from any thread).
    Falls back to system bell if no player is found.
    """

    def __init__(self, live_config: LiveConfig):
        self._cfg = live_config
        self._last_alarm_time: float = 0.0
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._alarm_active = False
        self._tmp_dir = tempfile.mkdtemp(prefix="eyeguard_")

        if _AUDIO_PLAYER is None:
            logger.warning(
                "No audio player found (pw-play, paplay, aplay) — "
                "alarm will use system bell (\\a)"
            )
        else:
            logger.info("Using audio player: %s", _AUDIO_PLAYER[0])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def trigger_alarm(self) -> None:
        """Play the alarm sound, respecting cooldown."""
        with self._lock:
            now = time.monotonic()
            if now - self._last_alarm_time < self._cfg.timing.alarm_cooldown:
                return  # still in cooldown

            self._last_alarm_time = now
            self._alarm_active = True
            sound_file = self._cfg.alarm.sound_file
            self._play_sound(sound_file)
            logger.info("Alarm triggered: %s", sound_file)

    def trigger_escalated_alarm(self) -> None:
        """Play the escalated (louder/more urgent) alarm sound."""
        with self._lock:
            self._alarm_active = True
            sound_file = self._cfg.alarm.escalated_sound_file
            self._play_sound(sound_file)
            logger.warning("Escalated alarm triggered: %s", sound_file)

    def cancel_alarm(self) -> None:
        """Stop the currently playing alarm immediately."""
        with self._lock:
            self._alarm_active = False
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
            logger.info("Alarm cancelled")

    @property
    def is_alarming(self) -> bool:
        return self._alarm_active

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _play_sound(self, filename: str) -> None:
        """Play a WAV file, scaled by volume, via subprocess."""
        # Kill any currently playing sound first
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

        if _AUDIO_PLAYER is not None:
            path = self._resolve_sound_path(filename)
            if path and path.exists():
                try:
                    volume = self._cfg.alarm.volume
                    # Write volume-scaled WAV to temp file
                    tmp_wav = Path(self._tmp_dir) / f"scaled_{Path(filename).name}"
                    if not _write_scaled_wav(path, tmp_wav, volume):
                        print("\a", end="", flush=True)
                        return
                    self._proc = subprocess.Popen(
                        _AUDIO_PLAYER + [str(tmp_wav)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception as exc:
                    logger.error("Failed to play %s: %s", path, exc)

        # Fallback: terminal bell
        print("\a", end="", flush=True)

    def _resolve_sound_path(self, filename: str) -> Optional[Path]:
        """Find the alarm sound file — first check resources, then absolute."""
        res_path = get_resource_path(filename)
        if res_path.exists():
            return res_path

        abs_path = Path(filename)
        if abs_path.is_absolute() and abs_path.exists():
            return abs_path

        logger.warning("Sound file not found: %s", filename)
        return None
