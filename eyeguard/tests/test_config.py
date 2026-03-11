"""Tests for eyeguard.config — TOML loading and LiveConfig."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from eyeguard.config import AppConfig, LiveConfig, load_config, _apply_section, CameraConfig


class TestLiveConfig:

    def test_default_values(self):
        live = LiveConfig()
        assert live.camera.device_id == 0
        assert live.detection.ear_threshold == 0.21
        assert live.timing.unfocused_timeout == 3.0

    def test_update(self):
        live = LiveConfig()
        live.update(timing={"unfocused_timeout": 5.0})
        assert live.timing.unfocused_timeout == 5.0

    def test_update_unknown_section(self):
        live = LiveConfig()
        # Should not raise, just log a warning
        live.update(nonexistent={"foo": "bar"})

    def test_update_unknown_key(self):
        live = LiveConfig()
        live.update(timing={"nonexistent_key": 99.0})
        # Should not raise, just log a warning
        assert not hasattr(live.timing, "nonexistent_key")


class TestApplySection:

    def test_apply_valid_keys(self):
        cam = CameraConfig()
        _apply_section(cam, {"device_id": 2, "fps": 30}, "camera")
        assert cam.device_id == 2
        assert cam.fps == 30

    def test_apply_ignores_unknown(self):
        cam = CameraConfig()
        _apply_section(cam, {"unknown_key": "value"}, "camera")
        # should not add attribute
        assert not hasattr(cam, "unknown_key")


class TestLoadConfig:

    def test_load_creates_default_if_missing(self):
        """When no config file exists, load_config should create one."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("eyeguard.config.get_config_dir", return_value=Path(tmpdir)):
                live = load_config()
                assert live.camera.device_id == 0
                config_file = Path(tmpdir) / "config.toml"
                assert config_file.exists(), "Default config should be created"
