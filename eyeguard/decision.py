"""
EyeGuard decision — Focus state machine with hysteresis debounce.
"""

import enum
import logging
import time
from typing import Optional

from .config import LiveConfig
from .gaze import GazeResult

logger = logging.getLogger("eyeguard.decision")


class FocusState(enum.Enum):
    """States in the focus monitoring state machine."""

    FOCUSED = "focused"
    POSSIBLY_UNFOCUSED = "possibly_unfocused"
    UNFOCUSED = "unfocused"
    ALARM_ACTIVE = "alarm_active"
    ALARM_ESCALATED = "alarm_escalated"
    EYES_CLOSED = "eyes_closed"
    NO_FACE = "no_face"


class FocusEvent(enum.Enum):
    """Events emitted by the decision engine."""

    NONE = "none"
    TRIGGER_ALARM = "trigger_alarm"
    ESCALATE_ALARM = "escalate_alarm"
    CANCEL_ALARM = "cancel_alarm"
    WARN_NO_FACE = "warn_no_face"
    WARN_EYES_CLOSED = "warn_eyes_closed"


class FocusDecisionEngine:
    """Stateful focus classification engine.

    Processes gaze results frame-by-frame and emits events based on the
    focus state machine transitions defined in the architecture.
    """

    def __init__(self, live_config: LiveConfig):
        self._cfg = live_config
        self._state = FocusState.FOCUSED
        self._state_entered_at: float = time.monotonic()
        self._paused = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> FocusState:
        return self._state

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True
        logger.info("Decision engine paused")

    def resume(self) -> None:
        self._paused = False
        self._transition(FocusState.FOCUSED)
        logger.info("Decision engine resumed")

    def process(self, gaze: Optional[GazeResult]) -> FocusEvent:
        """Process a single frame's gaze result and return any event to act on.

        Pass ``None`` when no face is detected in the frame.
        """
        if self._paused:
            return FocusEvent.NONE

        now = time.monotonic()
        elapsed = now - self._state_entered_at
        timing = self._cfg.timing
        detection = self._cfg.detection

        # ------ No face detected ------
        if gaze is None:
            return self._handle_no_face(elapsed, timing.no_face_timeout)

        # ------ Eyes closed ------
        if not gaze.eyes_open:
            return self._handle_eyes_closed(elapsed, timing.eyes_closed_timeout)

        # ------ Determine if looking at screen ------
        looking = gaze.is_looking_at_screen(
            ipr_x_range=detection.ipr_x_range,
            ipr_y_range=detection.ipr_y_range,
            yaw_max=detection.head_yaw_max,
            pitch_max=detection.head_pitch_max,
        )

        if looking:
            return self._handle_focused()
        else:
            return self._handle_unfocused(elapsed, timing)

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_focused(self) -> FocusEvent:
        """User is definitely looking at the screen."""
        if self._state in (
            FocusState.ALARM_ACTIVE,
            FocusState.ALARM_ESCALATED,
            FocusState.UNFOCUSED,
        ):
            event = FocusEvent.CANCEL_ALARM
        else:
            event = FocusEvent.NONE

        self._transition(FocusState.FOCUSED)
        return event

    def _handle_unfocused(self, elapsed: float, timing) -> FocusEvent:
        """User's gaze is off screen."""
        if self._state == FocusState.FOCUSED:
            self._transition(FocusState.POSSIBLY_UNFOCUSED)
            return FocusEvent.NONE

        if self._state == FocusState.POSSIBLY_UNFOCUSED:
            if elapsed >= timing.unfocused_timeout:
                self._transition(FocusState.UNFOCUSED)
                return FocusEvent.TRIGGER_ALARM
            return FocusEvent.NONE

        if self._state == FocusState.UNFOCUSED:
            # Already alarming — check escalation
            self._transition(FocusState.ALARM_ACTIVE)
            return FocusEvent.TRIGGER_ALARM

        if self._state == FocusState.ALARM_ACTIVE:
            if elapsed >= timing.escalation_timeout:
                self._transition(FocusState.ALARM_ESCALATED)
                return FocusEvent.ESCALATE_ALARM
            return FocusEvent.NONE

        if self._state == FocusState.ALARM_ESCALATED:
            return FocusEvent.NONE  # already at max

        # From EYES_CLOSED or NO_FACE but now we see gaze off-screen
        self._transition(FocusState.POSSIBLY_UNFOCUSED)
        return FocusEvent.NONE

    def _handle_no_face(self, elapsed: float, timeout: float) -> FocusEvent:
        """No face detected in this frame."""
        if self._state != FocusState.NO_FACE:
            self._transition(FocusState.NO_FACE)
            return FocusEvent.NONE

        if elapsed >= timeout:
            self._transition(FocusState.UNFOCUSED)
            return FocusEvent.WARN_NO_FACE

        return FocusEvent.NONE

    def _handle_eyes_closed(self, elapsed: float, timeout: float) -> FocusEvent:
        """Eyes are closed (EAR below threshold)."""
        if self._state != FocusState.EYES_CLOSED:
            self._transition(FocusState.EYES_CLOSED)
            return FocusEvent.NONE

        if elapsed >= timeout:
            self._transition(FocusState.UNFOCUSED)
            return FocusEvent.WARN_EYES_CLOSED

        return FocusEvent.NONE

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _transition(self, new_state: FocusState) -> None:
        """Transition to a new state, resetting the timer."""
        if new_state != self._state:
            logger.debug("State: %s → %s", self._state.value, new_state.value)
            self._state = new_state
            self._state_entered_at = time.monotonic()
