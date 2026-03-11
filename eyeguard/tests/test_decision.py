"""Tests for eyeguard.decision — Focus state machine transitions."""

import time
from unittest.mock import patch

import pytest

from eyeguard.config import LiveConfig, AppConfig
from eyeguard.decision import FocusDecisionEngine, FocusState, FocusEvent
from eyeguard.gaze import GazeResult


def _focused_gaze() -> GazeResult:
    """Return a GazeResult that indicates focused on screen."""
    return GazeResult(
        ear_left=0.30, ear_right=0.30, ear_avg=0.30,
        ipr_x_left=0.50, ipr_x_right=0.50,
        ipr_y_left=0.50, ipr_y_right=0.50,
        ipr_x_avg=0.50, ipr_y_avg=0.50,
        yaw=0.0, pitch=0.0,
    )


def _unfocused_gaze() -> GazeResult:
    """Return a GazeResult that indicates NOT focused on screen."""
    return GazeResult(
        ear_left=0.30, ear_right=0.30, ear_avg=0.30,
        ipr_x_left=0.10, ipr_x_right=0.10,  # looking far off
        ipr_y_left=0.50, ipr_y_right=0.50,
        ipr_x_avg=0.10, ipr_y_avg=0.50,
        yaw=40.0, pitch=0.0,  # head turned
    )


def _eyes_closed_gaze() -> GazeResult:
    """Return a GazeResult with eyes closed."""
    return GazeResult(
        ear_left=0.10, ear_right=0.10, ear_avg=0.10,
        ipr_x_left=0.50, ipr_x_right=0.50,
        ipr_y_left=0.50, ipr_y_right=0.50,
        ipr_x_avg=0.50, ipr_y_avg=0.50,
        yaw=0.0, pitch=0.0,
    )


def _make_engine(unfocused_timeout=0.1, eyes_closed_timeout=0.1, no_face_timeout=0.1) -> FocusDecisionEngine:
    """Create an engine with fast timeouts for testing."""
    cfg = AppConfig()
    cfg.timing.unfocused_timeout = unfocused_timeout
    cfg.timing.eyes_closed_timeout = eyes_closed_timeout
    cfg.timing.no_face_timeout = no_face_timeout
    cfg.timing.escalation_timeout = 0.2
    return FocusDecisionEngine(LiveConfig(cfg))


class TestFocusStateMachine:

    def test_starts_focused(self):
        engine = _make_engine()
        assert engine.state == FocusState.FOCUSED

    def test_stays_focused_when_looking(self):
        engine = _make_engine()
        event = engine.process(_focused_gaze())
        assert engine.state == FocusState.FOCUSED
        assert event == FocusEvent.NONE

    def test_transitions_to_possibly_unfocused(self):
        engine = _make_engine()
        event = engine.process(_unfocused_gaze())
        assert engine.state == FocusState.POSSIBLY_UNFOCUSED
        assert event == FocusEvent.NONE

    def test_returns_to_focused_on_quick_glance(self):
        engine = _make_engine()
        engine.process(_unfocused_gaze())
        assert engine.state == FocusState.POSSIBLY_UNFOCUSED
        event = engine.process(_focused_gaze())
        assert engine.state == FocusState.FOCUSED
        assert event == FocusEvent.NONE

    def test_triggers_alarm_after_timeout(self):
        engine = _make_engine(unfocused_timeout=0.05)
        engine.process(_unfocused_gaze())
        time.sleep(0.06)
        event = engine.process(_unfocused_gaze())
        assert event == FocusEvent.TRIGGER_ALARM

    def test_cancel_alarm_on_refocus(self):
        engine = _make_engine(unfocused_timeout=0.05)
        engine.process(_unfocused_gaze())
        time.sleep(0.06)
        engine.process(_unfocused_gaze())  # triggers alarm
        event = engine.process(_focused_gaze())
        assert event == FocusEvent.CANCEL_ALARM
        assert engine.state == FocusState.FOCUSED

    def test_no_face_triggers_warning(self):
        engine = _make_engine(no_face_timeout=0.05)
        engine.process(None)  # no face
        assert engine.state == FocusState.NO_FACE
        time.sleep(0.06)
        event = engine.process(None)
        assert event == FocusEvent.WARN_NO_FACE

    def test_eyes_closed_triggers_warning(self):
        engine = _make_engine(eyes_closed_timeout=0.05)
        engine.process(_eyes_closed_gaze())
        assert engine.state == FocusState.EYES_CLOSED
        time.sleep(0.06)
        event = engine.process(_eyes_closed_gaze())
        assert event == FocusEvent.WARN_EYES_CLOSED

    def test_pause_resume(self):
        engine = _make_engine()
        engine.pause()
        assert engine.paused is True
        event = engine.process(_unfocused_gaze())
        assert event == FocusEvent.NONE  # should ignore input

        engine.resume()
        assert engine.paused is False
        assert engine.state == FocusState.FOCUSED
