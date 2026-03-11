"""
EyeGuard capture — Threaded webcam frame capture with reconnect logic.
"""

import logging
import queue
import threading
import time
from typing import Optional

import cv2
import numpy as np

from .config import LiveConfig
from .constants import FRAME_QUEUE_SIZE

logger = logging.getLogger("eyeguard.capture")


class CaptureThread(threading.Thread):
    """Background thread that continuously reads frames from the webcam.

    Frames are placed on a bounded queue (drop-oldest policy) so the
    consumer always gets the most recent frame.
    """

    def __init__(self, live_config: LiveConfig):
        super().__init__(daemon=True, name="CaptureThread")
        self._live_config = live_config
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=FRAME_QUEUE_SIZE
        )
        self._stop_event = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_ok = threading.Event()
        self._retry_delay = 2.0  # seconds between reconnect attempts

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_frame(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        """Return the most recent frame, or None if unavailable."""
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_camera_ok(self) -> bool:
        """Return True if the camera is currently connected and readable."""
        return self._camera_ok.is_set()

    def stop(self) -> None:
        """Signal the capture thread to stop."""
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Thread body
    # ------------------------------------------------------------------

    def run(self) -> None:
        logger.info("Capture thread started")
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._open_camera()
                if self._cap is None:
                    self._camera_ok.clear()
                    logger.warning(
                        "Camera unavailable, retrying in %.1fs", self._retry_delay
                    )
                    self._stop_event.wait(self._retry_delay)
                    continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                logger.warning("Failed to read frame — reconnecting")
                self._release_camera()
                self._camera_ok.clear()
                continue

            self._camera_ok.set()

            # Drop-oldest policy: if queue is full, discard oldest frame
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put(frame)

            # Throttle to target FPS
            target_delay = 1.0 / max(self._live_config.camera.fps, 1)
            time.sleep(target_delay)

        self._release_camera()
        logger.info("Capture thread stopped")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_camera(self) -> None:
        """Attempt to open the webcam device."""
        cam_cfg = self._live_config.camera
        try:
            cap = cv2.VideoCapture(cam_cfg.device_id)
            if not cap.isOpened():
                cap.release()
                self._cap = None
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.resolution[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.resolution[1])
            cap.set(cv2.CAP_PROP_FPS, cam_cfg.fps)

            self._cap = cap
            logger.info(
                "Opened camera %d @ %dx%d",
                cam_cfg.device_id,
                cam_cfg.resolution[0],
                cam_cfg.resolution[1],
            )
        except Exception as exc:
            logger.error("Error opening camera: %s", exc)
            self._cap = None

    def _release_camera(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
