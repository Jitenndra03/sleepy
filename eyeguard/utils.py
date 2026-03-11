"""
EyeGuard utilities — logging setup, brightness analysis, and helpers.
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np


def get_data_dir() -> Path:
    """Return the XDG-compliant data directory for EyeGuard."""
    xdg = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
    data_dir = Path(xdg) / "eyeguard"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_config_dir() -> Path:
    """Return the XDG-compliant config directory for EyeGuard."""
    xdg = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    config_dir = Path(xdg) / "eyeguard"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def setup_logging(debug: bool = False) -> logging.Logger:
    """Configure application-level logging.

    Logs go to both stderr and a rotating file in the data directory.
    """
    logger = logging.getLogger("eyeguard")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if debug else logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler
    log_file = get_data_dir() / "eyeguard.log"
    try:
        from logging.handlers import RotatingFileHandler

        file_handler = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        logger.warning("Could not create log file at %s", log_file)

    return logger


def analyze_brightness(frame: np.ndarray) -> float:
    """Return mean brightness (0-255) of a BGR frame.

    Used to detect extremely low-light or overexposed conditions.
    """
    if frame is None or frame.size == 0:
        return 0.0
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame
    return float(gray.mean())


def is_display_available() -> bool:
    """Check if a display server (X11 or Wayland) is available."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def get_resource_path(filename: str) -> Path:
    """Return absolute path to a bundled resource file."""
    return Path(__file__).parent / "resources" / filename
