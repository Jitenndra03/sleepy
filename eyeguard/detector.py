"""
EyeGuard detector — MediaPipe FaceLandmarker (Tasks API) wrapper.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from .constants import FACE_MESH_CONFIDENCE

logger = logging.getLogger("eyeguard.detector")

# Path to the bundled face_landmarker.task model
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "resources", "face_landmarker.task")


@dataclass
class FaceLandmarks:
    """Container for a single face's normalized landmark coordinates."""

    landmarks: np.ndarray  # shape (478, 3), values in [0, 1]
    image_width: int
    image_height: int

    def pixel_coords(self, index: int) -> tuple[int, int]:
        """Return (x, y) pixel coordinates for a landmark index."""
        lm = self.landmarks[index]
        return int(lm[0] * self.image_width), int(lm[1] * self.image_height)

    def normalized(self, index: int) -> tuple[float, float, float]:
        """Return (x, y, z) normalized coordinates for a landmark index."""
        lm = self.landmarks[index]
        return float(lm[0]), float(lm[1]), float(lm[2])

    def pixel_coords_array(self, indices: list[int]) -> np.ndarray:
        """Return pixel coordinates for multiple indices as (N, 2) array."""
        pts = self.landmarks[indices, :2].copy()
        pts[:, 0] *= self.image_width
        pts[:, 1] *= self.image_height
        return pts.astype(np.float64)


class FaceDetector:
    """Wraps MediaPipe FaceLandmarker (Tasks API) to extract facial landmarks."""

    def __init__(
        self,
        max_faces: int = 1,
        min_detection_confidence: float = FACE_MESH_CONFIDENCE,
        min_tracking_confidence: float = FACE_MESH_CONFIDENCE,
    ):
        if not os.path.isfile(_MODEL_PATH):
            raise FileNotFoundError(
                f"FaceLandmarker model not found at {_MODEL_PATH}. "
                "Download it from https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0
        logger.info("FaceDetector initialized (max_faces=%d)", max_faces)

    def detect(self, frame: np.ndarray) -> Optional[FaceLandmarks]:
        """Process a BGR frame and return landmarks for the primary face.

        Returns None if no face is detected. If multiple faces are detected,
        returns the one with the largest bounding box (closest to camera).
        """
        h, w = frame.shape[:2]

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamps must be monotonically increasing for VIDEO mode
        self._frame_timestamp_ms += 33  # ~30fps tick
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        if not result.face_landmarks:
            return None

        # Pick the best face (largest bbox area) if multiple detected
        if len(result.face_landmarks) == 1:
            best = result.face_landmarks[0]
        else:
            best = self._pick_largest_face(result.face_landmarks, w, h)

        # Convert list of NormalizedLandmark to numpy array
        lm_array = np.array(
            [(lm.x, lm.y, lm.z) for lm in best], dtype=np.float64
        )

        return FaceLandmarks(landmarks=lm_array, image_width=w, image_height=h)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()

    @staticmethod
    def _pick_largest_face(
        face_landmarks_list: list, img_w: int, img_h: int
    ):
        """Select the face with the largest bounding box."""
        best = None
        best_area = -1.0

        for landmarks in face_landmarks_list:
            xs = [lm.x for lm in landmarks]
            ys = [lm.y for lm in landmarks]
            bw = (max(xs) - min(xs)) * img_w
            bh = (max(ys) - min(ys)) * img_h
            area = bw * bh
            if area > best_area:
                best_area = area
                best = landmarks

        return best
