"""
EyeGuard app — Main application orchestrator.

Spawns the capture thread, runs the detection/decision loop, and connects
everything to the UI and alert manager.
"""

import logging
import signal
import sys
import threading
import time
from typing import Optional

from .alert import AlertManager
from .capture import CaptureThread
from .config import LiveConfig, load_config
from .decision import FocusDecisionEngine, FocusEvent, FocusState
from .detector import FaceDetector
from .gaze import analyze_gaze
from .utils import analyze_brightness, is_display_available, setup_logging

logger = logging.getLogger("eyeguard.app")

# Status colors for tray
_COLORS = {
    FocusState.FOCUSED: "#4CAF50",           # green
    FocusState.POSSIBLY_UNFOCUSED: "#FF9800", # orange
    FocusState.UNFOCUSED: "#F44336",          # red
    FocusState.ALARM_ACTIVE: "#F44336",       # red
    FocusState.ALARM_ESCALATED: "#D32F2F",    # dark red
    FocusState.EYES_CLOSED: "#FF9800",        # orange
    FocusState.NO_FACE: "#9E9E9E",            # grey
}

_TOOLTIPS = {
    FocusState.FOCUSED: "EyeGuard — Focused ✓",
    FocusState.POSSIBLY_UNFOCUSED: "EyeGuard — Checking…",
    FocusState.UNFOCUSED: "EyeGuard — Not Focused ✗",
    FocusState.ALARM_ACTIVE: "EyeGuard — ALARM!",
    FocusState.ALARM_ESCALATED: "EyeGuard — ALARM (escalated)!",
    FocusState.EYES_CLOSED: "EyeGuard — Eyes Closed",
    FocusState.NO_FACE: "EyeGuard — No Face Detected",
}


class EyeGuardApp:
    """Top-level application controller."""

    def __init__(self, debug: bool = False, headless: bool = False):
        self._debug = debug
        self._headless = headless
        self._logger = setup_logging(debug=debug)
        self._live_config = load_config()
        self._stop_event = threading.Event()

        # Core components
        self._capture: Optional[CaptureThread] = None
        self._detector: Optional[FaceDetector] = None
        self._decision: Optional[FocusDecisionEngine] = None
        self._alert: Optional[AlertManager] = None
        self._tray = None  # EyeGuardTray or HeadlessTray

        # Processing thread
        self._proc_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def run(self) -> int:
        """Start the application. Returns exit code."""
        logger.info("EyeGuard v0.1.0 starting")

        # Startup checks
        if not self._headless and not is_display_available():
            logger.error("No display server available (set --headless for no-UI mode)")
            return 1

        # Init components
        self._capture = CaptureThread(self._live_config)
        self._detector = FaceDetector()
        self._decision = FocusDecisionEngine(self._live_config)
        self._alert = AlertManager(self._live_config)

        # Start capture thread
        self._capture.start()

        # Wait a moment for camera
        time.sleep(1.0)
        if not self._capture.is_camera_ok():
            logger.warning("Camera not ready — will retry in background")

        # Start processing thread
        self._proc_thread = threading.Thread(
            target=self._processing_loop, daemon=True, name="ProcessingLoop"
        )
        self._proc_thread.start()

        # Run UI (blocks on Qt event loop, or simple sleep loop for headless)
        return self._run_ui()

    def _run_ui(self) -> int:
        """Start the UI event loop."""
        if self._headless:
            from .ui import HeadlessTray

            self._tray = HeadlessTray()
            logger.info("Running in headless mode (Ctrl+C to quit)")

            # Handle SIGINT
            signal.signal(signal.SIGINT, lambda *_: self.shutdown())

            try:
                while not self._stop_event.is_set():
                    self._stop_event.wait(1.0)
            except KeyboardInterrupt:
                pass

            self.shutdown()
            return 0
        else:
            try:
                from PyQt6.QtWidgets import QApplication
                from .ui import EyeGuardTray
            except ImportError:
                logger.error("PyQt6 not installed. Install it or use --headless.")
                self.shutdown()
                return 1

            app = QApplication(sys.argv)
            app.setQuitOnLastWindowClosed(False)

            self._tray = EyeGuardTray(
                app=app,
                live_config=self._live_config,
                on_pause=self._on_pause,
                on_resume=self._on_resume,
                on_quit=self.shutdown,
            )

            # Handle SIGINT in Qt context
            signal.signal(signal.SIGINT, lambda *_: app.quit())

            # Periodic timer to allow signal handling
            from PyQt6.QtCore import QTimer

            timer = QTimer()
            timer.start(500)
            timer.timeout.connect(lambda: None)

            exit_code = app.exec()
            self.shutdown()
            return exit_code

    # ------------------------------------------------------------------
    # Processing loop
    # ------------------------------------------------------------------

    def _processing_loop(self) -> None:
        """Main loop: grab frame → detect → analyze → decide → alert."""
        logger.info("Processing loop started")
        frame_count = 0

        while not self._stop_event.is_set():
            frame = self._capture.get_frame(timeout=0.5)
            if frame is None:
                if not self._capture.is_camera_ok() and self._tray:
                    self._tray.request_status_update("EyeGuard — Camera Unavailable", "#9E9E9E")
                continue

            frame_count += 1

            # Optional: check brightness every 30 frames
            if frame_count % 30 == 0:
                brightness = analyze_brightness(frame)
                if brightness < 30:
                    logger.debug("Low light: brightness=%.1f", brightness)
                elif brightness > 240:
                    logger.debug("Overexposed: brightness=%.1f", brightness)

            # Detect face
            try:
                landmarks = self._detector.detect(frame)
            except Exception as exc:
                logger.error("Detection error: %s", exc)
                continue

            # Analyze gaze
            gaze = None
            if landmarks is not None:
                try:
                    gaze = analyze_gaze(landmarks)
                except Exception as exc:
                    logger.error("Gaze analysis error: %s", exc)

            # Decision
            event = self._decision.process(gaze)

            # Act on events
            self._handle_event(event)

            # Update tray
            if self._tray and frame_count % 3 == 0:
                state = self._decision.state
                self._tray.request_status_update(
                    _TOOLTIPS.get(state, "EyeGuard"),
                    _COLORS.get(state, "#9E9E9E"),
                )

                # Send live metrics and camera preview to UI
                if gaze is not None:
                    self._tray.request_metrics_update(
                        ear=gaze.ear_avg,
                        ipr_x=gaze.ipr_x_avg,
                        ipr_y=gaze.ipr_y_avg,
                        yaw=gaze.yaw,
                        pitch=gaze.pitch,
                    )
                if frame is not None:
                    self._tray.request_frame_update(frame)

        logger.info("Processing loop stopped")

    def _handle_event(self, event: FocusEvent) -> None:
        """Dispatch a focus event to the alert manager."""
        if event == FocusEvent.TRIGGER_ALARM:
            self._alert.trigger_alarm()
        elif event == FocusEvent.ESCALATE_ALARM:
            self._alert.trigger_escalated_alarm()
        elif event == FocusEvent.CANCEL_ALARM:
            self._alert.cancel_alarm()
        elif event == FocusEvent.WARN_NO_FACE:
            self._alert.trigger_alarm()
            if self._tray:
                self._tray.show_notification(
                    "EyeGuard", "No face detected — are you at your desk?"
                )
        elif event == FocusEvent.WARN_EYES_CLOSED:
            self._alert.trigger_alarm()
            if self._tray:
                self._tray.show_notification(
                    "EyeGuard", "Eyes closed for too long!"
                )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_pause(self) -> None:
        if self._decision:
            self._decision.pause()
        if self._alert:
            self._alert.cancel_alarm()

    def _on_resume(self) -> None:
        if self._decision:
            self._decision.resume()

    def shutdown(self) -> None:
        """Gracefully stop all components."""
        logger.info("Shutting down…")
        self._stop_event.set()

        if self._capture:
            self._capture.stop()
            self._capture.join(timeout=3.0)

        if self._detector:
            self._detector.close()

        logger.info("EyeGuard shut down")
