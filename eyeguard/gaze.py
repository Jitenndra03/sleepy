"""
EyeGuard gaze — Eye Aspect Ratio, Iris Position Ratio, and head-pose math.

All functions are pure numpy operations on landmark coordinates.
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from . import constants as C
from .detector import FaceLandmarks

logger = logging.getLogger("eyeguard.gaze")


@dataclass
class GazeResult:
    """Aggregate result of gaze analysis for a single frame."""

    ear_left: float
    ear_right: float
    ear_avg: float
    ipr_x_left: float
    ipr_x_right: float
    ipr_y_left: float
    ipr_y_right: float
    ipr_x_avg: float
    ipr_y_avg: float
    yaw: float   # degrees
    pitch: float  # degrees

    @property
    def eyes_open(self) -> bool:
        return self.ear_avg >= C.DEFAULT_EAR_THRESHOLD

    def is_looking_at_screen(
        self,
        ipr_x_range: tuple[float, float] = (C.DEFAULT_IPR_X_MIN, C.DEFAULT_IPR_X_MAX),
        ipr_y_range: tuple[float, float] = (C.DEFAULT_IPR_Y_MIN, C.DEFAULT_IPR_Y_MAX),
        yaw_max: float = C.DEFAULT_HEAD_YAW_MAX,
        pitch_max: float = C.DEFAULT_HEAD_PITCH_MAX,
    ) -> bool:
        """Return True if gaze metrics suggest looking at the screen."""
        iris_ok = (
            ipr_x_range[0] <= self.ipr_x_avg <= ipr_x_range[1]
            and ipr_y_range[0] <= self.ipr_y_avg <= ipr_y_range[1]
        )
        head_ok = abs(self.yaw) <= yaw_max and abs(self.pitch) <= pitch_max
        return iris_ok and head_ok


# ---------------------------------------------------------------------------
# Eye Aspect Ratio (EAR)
# ---------------------------------------------------------------------------

def calc_ear(landmarks: FaceLandmarks, eye_indices: list[int]) -> float:
    """Compute Eye Aspect Ratio for one eye.

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    Where p1..p6 are the 6 eye contour landmarks in order:
    lateral corner, top-1, top-2, medial corner, bottom-2, bottom-1
    """
    pts = landmarks.pixel_coords_array(eye_indices)  # (6, 2)
    # Vertical distances
    v1 = np.linalg.norm(pts[1] - pts[5])  # p2 - p6
    v2 = np.linalg.norm(pts[2] - pts[4])  # p3 - p5
    # Horizontal distance
    h = np.linalg.norm(pts[0] - pts[3])   # p1 - p4

    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


# ---------------------------------------------------------------------------
# Iris Position Ratio (IPR)
# ---------------------------------------------------------------------------

def calc_ipr(
    landmarks: FaceLandmarks,
    iris_indices: list[int],
    corner_indices: list[int],
    vertical_indices: list[int],
) -> tuple[float, float]:
    """Compute horizontal and vertical iris position ratios.

    IPR_x = (iris_center.x - left_corner.x) / (right_corner.x - left_corner.x)
    IPR_y = (iris_center.y - top.y) / (bottom.y - top.y)

    Returns (ipr_x, ipr_y), each in [0, 1].
    """
    # Iris center = average of 4 iris landmarks
    iris_pts = landmarks.pixel_coords_array(iris_indices)  # (4, 2)
    iris_center = iris_pts.mean(axis=0)

    # Eye corners
    corner_pts = landmarks.pixel_coords_array(corner_indices)  # (2, 2)
    left_corner, right_corner = corner_pts[0], corner_pts[1]

    # Vertical bounds
    vert_pts = landmarks.pixel_coords_array(vertical_indices)  # (2, 2)
    top, bottom = vert_pts[0], vert_pts[1]

    # Horizontal IPR
    dx = right_corner[0] - left_corner[0]
    if abs(dx) < 1e-6:
        ipr_x = 0.5
    else:
        ipr_x = (iris_center[0] - left_corner[0]) / dx

    # Vertical IPR
    dy = bottom[1] - top[1]
    if abs(dy) < 1e-6:
        ipr_y = 0.5
    else:
        ipr_y = (iris_center[1] - top[1]) / dy

    return float(np.clip(ipr_x, 0, 1)), float(np.clip(ipr_y, 0, 1))


# ---------------------------------------------------------------------------
# Head Pose Estimation
# ---------------------------------------------------------------------------

def estimate_head_pose(landmarks: FaceLandmarks) -> tuple[float, float]:
    """Estimate head pitch and yaw using solvePnP.

    Returns (yaw_degrees, pitch_degrees).
    """
    # 2D image points
    image_pts = landmarks.pixel_coords_array(C.HEAD_POSE_LANDMARKS)  # (6, 2)

    # 3D model points
    model_pts = np.array(C.HEAD_POSE_3D_POINTS, dtype=np.float64)

    # Approximate camera matrix
    w, h = landmarks.image_width, landmarks.image_height
    focal_length = w
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        model_pts, image_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Decompose to Euler angles
    # Pitch = rotation around X, Yaw = rotation around Y
    yaw = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))
    pitch = float(
        np.degrees(np.arctan2(-rmat[2, 0], np.sqrt(rmat[2, 1] ** 2 + rmat[2, 2] ** 2)))
    )

    return yaw, pitch


# ---------------------------------------------------------------------------
# Combined analysis
# ---------------------------------------------------------------------------

def analyze_gaze(landmarks: FaceLandmarks) -> GazeResult:
    """Run full gaze analysis on a set of face landmarks.

    Computes EAR, IPR, and head pose in one call.
    """
    # EAR
    ear_left = calc_ear(landmarks, C.LEFT_EYE_EAR)
    ear_right = calc_ear(landmarks, C.RIGHT_EYE_EAR)
    ear_avg = (ear_left + ear_right) / 2.0

    # IPR — left eye
    ipr_x_left, ipr_y_left = calc_ipr(
        landmarks, C.LEFT_IRIS, C.LEFT_EYE_CORNERS, C.LEFT_EYE_VERTICAL
    )
    # IPR — right eye
    ipr_x_right, ipr_y_right = calc_ipr(
        landmarks, C.RIGHT_IRIS, C.RIGHT_EYE_CORNERS, C.RIGHT_EYE_VERTICAL
    )

    ipr_x_avg = (ipr_x_left + ipr_x_right) / 2.0
    ipr_y_avg = (ipr_y_left + ipr_y_right) / 2.0

    # Head pose
    yaw, pitch = estimate_head_pose(landmarks)

    return GazeResult(
        ear_left=ear_left,
        ear_right=ear_right,
        ear_avg=ear_avg,
        ipr_x_left=ipr_x_left,
        ipr_x_right=ipr_x_right,
        ipr_y_left=ipr_y_left,
        ipr_y_right=ipr_y_right,
        ipr_x_avg=ipr_x_avg,
        ipr_y_avg=ipr_y_avg,
        yaw=yaw,
        pitch=pitch,
    )
