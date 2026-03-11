"""Tests for eyeguard.gaze — EAR, IPR, and head-pose calculations."""

import numpy as np
import pytest

from eyeguard import constants as C
from eyeguard.detector import FaceLandmarks
from eyeguard.gaze import calc_ear, calc_ipr, GazeResult


# ---------------------------------------------------------------------------
# Helper: build a minimal FaceLandmarks from a dict of {index: (x,y,z)}
# ---------------------------------------------------------------------------

def _make_landmarks(pts: dict[int, tuple[float, float, float]], w=640, h=480) -> FaceLandmarks:
    """Create a FaceLandmarks with 478 zero-landmarks, overriding given indices."""
    arr = np.zeros((478, 3), dtype=np.float64)
    for idx, (x, y, z) in pts.items():
        arr[idx] = [x / w, y / h, z]  # normalized
    return FaceLandmarks(landmarks=arr, image_width=w, image_height=h)


# ---------------------------------------------------------------------------
# EAR tests
# ---------------------------------------------------------------------------

class TestEAR:
    """Test Eye Aspect Ratio calculations."""

    def test_wide_open_eye(self):
        """A wide-open eye should have EAR well above threshold."""
        # Simulate 6 points forming a wide-open eye shape
        pts = {
            C.RIGHT_EYE_EAR[0]: (100, 200, 0),  # p1: lateral corner
            C.RIGHT_EYE_EAR[1]: (120, 180, 0),  # p2: top-1
            C.RIGHT_EYE_EAR[2]: (140, 178, 0),  # p3: top-2
            C.RIGHT_EYE_EAR[3]: (160, 200, 0),  # p4: medial corner
            C.RIGHT_EYE_EAR[4]: (140, 222, 0),  # p5: bottom-2
            C.RIGHT_EYE_EAR[5]: (120, 220, 0),  # p6: bottom-1
        }
        lm = _make_landmarks(pts)
        ear = calc_ear(lm, C.RIGHT_EYE_EAR)
        assert ear > C.DEFAULT_EAR_THRESHOLD, f"EAR {ear} should indicate open eye"

    def test_closed_eye(self):
        """A closed eye (top and bottom nearly touching) should have very low EAR."""
        pts = {
            C.RIGHT_EYE_EAR[0]: (100, 200, 0),  # p1
            C.RIGHT_EYE_EAR[1]: (120, 199, 0),  # p2 ≈ p6
            C.RIGHT_EYE_EAR[2]: (140, 199, 0),  # p3 ≈ p5
            C.RIGHT_EYE_EAR[3]: (160, 200, 0),  # p4
            C.RIGHT_EYE_EAR[4]: (140, 201, 0),  # p5
            C.RIGHT_EYE_EAR[5]: (120, 201, 0),  # p6
        }
        lm = _make_landmarks(pts)
        ear = calc_ear(lm, C.RIGHT_EYE_EAR)
        assert ear < C.DEFAULT_EAR_THRESHOLD, f"EAR {ear} should indicate closed eye"

    def test_ear_symmetry(self):
        """EAR should be the same regardless of which eye if landmarks are mirrored."""
        common_h = 200
        pts_r = {
            C.RIGHT_EYE_EAR[0]: (100, common_h, 0),
            C.RIGHT_EYE_EAR[1]: (120, common_h - 15, 0),
            C.RIGHT_EYE_EAR[2]: (140, common_h - 15, 0),
            C.RIGHT_EYE_EAR[3]: (160, common_h, 0),
            C.RIGHT_EYE_EAR[4]: (140, common_h + 15, 0),
            C.RIGHT_EYE_EAR[5]: (120, common_h + 15, 0),
        }
        pts_l = {
            C.LEFT_EYE_EAR[0]: (480, common_h, 0),
            C.LEFT_EYE_EAR[1]: (500, common_h - 15, 0),
            C.LEFT_EYE_EAR[2]: (520, common_h - 15, 0),
            C.LEFT_EYE_EAR[3]: (540, common_h, 0),
            C.LEFT_EYE_EAR[4]: (520, common_h + 15, 0),
            C.LEFT_EYE_EAR[5]: (500, common_h + 15, 0),
        }
        lm_r = _make_landmarks(pts_r)
        lm_l = _make_landmarks(pts_l)
        ear_r = calc_ear(lm_r, C.RIGHT_EYE_EAR)
        ear_l = calc_ear(lm_l, C.LEFT_EYE_EAR)
        assert abs(ear_r - ear_l) < 0.05, "Mirrored eyes should have similar EAR"


# ---------------------------------------------------------------------------
# IPR tests
# ---------------------------------------------------------------------------

class TestIPR:
    """Test Iris Position Ratio calculations."""

    def test_centered_iris(self):
        """An iris centered in the eye should give IPR ≈ 0.5."""
        pts = {
            # Right eye corners
            C.RIGHT_EYE_CORNERS[0]: (100, 200, 0),
            C.RIGHT_EYE_CORNERS[1]: (200, 200, 0),
            # Right eye vertical
            C.RIGHT_EYE_VERTICAL[0]: (150, 185, 0),  # top
            C.RIGHT_EYE_VERTICAL[1]: (150, 215, 0),  # bottom
            # Right iris (4 points around center at 150, 200)
            C.RIGHT_IRIS[0]: (145, 195, 0),
            C.RIGHT_IRIS[1]: (155, 195, 0),
            C.RIGHT_IRIS[2]: (155, 205, 0),
            C.RIGHT_IRIS[3]: (145, 205, 0),
        }
        lm = _make_landmarks(pts)
        ipr_x, ipr_y = calc_ipr(
            lm, C.RIGHT_IRIS, C.RIGHT_EYE_CORNERS, C.RIGHT_EYE_VERTICAL
        )
        assert 0.4 <= ipr_x <= 0.6, f"Centered iris ipr_x={ipr_x} should be ≈0.5"
        assert 0.4 <= ipr_y <= 0.6, f"Centered iris ipr_y={ipr_y} should be ≈0.5"

    def test_looking_left(self):
        """Iris shifted to the left corner should give low IPR_x."""
        pts = {
            C.RIGHT_EYE_CORNERS[0]: (100, 200, 0),
            C.RIGHT_EYE_CORNERS[1]: (200, 200, 0),
            C.RIGHT_EYE_VERTICAL[0]: (150, 185, 0),
            C.RIGHT_EYE_VERTICAL[1]: (150, 215, 0),
            # Iris shifted to left
            C.RIGHT_IRIS[0]: (105, 198, 0),
            C.RIGHT_IRIS[1]: (115, 198, 0),
            C.RIGHT_IRIS[2]: (115, 202, 0),
            C.RIGHT_IRIS[3]: (105, 202, 0),
        }
        lm = _make_landmarks(pts)
        ipr_x, _ = calc_ipr(
            lm, C.RIGHT_IRIS, C.RIGHT_EYE_CORNERS, C.RIGHT_EYE_VERTICAL
        )
        assert ipr_x < C.DEFAULT_IPR_X_MIN, f"IPR_x={ipr_x} should indicate looking left"


# ---------------------------------------------------------------------------
# GazeResult tests
# ---------------------------------------------------------------------------

class TestGazeResult:

    def test_is_looking_at_screen_centered(self):
        result = GazeResult(
            ear_left=0.30, ear_right=0.30, ear_avg=0.30,
            ipr_x_left=0.50, ipr_x_right=0.50,
            ipr_y_left=0.50, ipr_y_right=0.50,
            ipr_x_avg=0.50, ipr_y_avg=0.50,
            yaw=0.0, pitch=0.0,
        )
        assert result.eyes_open is True
        assert result.is_looking_at_screen() is True

    def test_not_looking_head_turned(self):
        result = GazeResult(
            ear_left=0.30, ear_right=0.30, ear_avg=0.30,
            ipr_x_left=0.50, ipr_x_right=0.50,
            ipr_y_left=0.50, ipr_y_right=0.50,
            ipr_x_avg=0.50, ipr_y_avg=0.50,
            yaw=45.0, pitch=0.0,  # head turned far right
        )
        assert result.is_looking_at_screen() is False
