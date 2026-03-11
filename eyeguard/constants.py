"""
EyeGuard constants — MediaPipe Face Mesh landmark indices and default thresholds.

MediaPipe Face Mesh provides 468 facial landmarks. This module defines the
specific indices used for eye aspect ratio (EAR), iris position ratio (IPR),
and head pose estimation.
"""

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh Landmark Indices
# ---------------------------------------------------------------------------

# Left eye contour (6 points for EAR calculation)
# Ordered: lateral corner, top-1, top-2, medial corner, bottom-2, bottom-1
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Right eye contour (6 points for EAR calculation)
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]

# Left iris landmarks (MediaPipe iris model indices)
LEFT_IRIS = [474, 475, 476, 477]

# Right iris landmarks
RIGHT_IRIS = [469, 470, 471, 472]

# Left eye corners (medial, lateral) for IPR
LEFT_EYE_CORNERS = [362, 263]

# Right eye corners (medial, lateral) for IPR
RIGHT_EYE_CORNERS = [33, 133]

# Left eye vertical bounds for IPR_y
LEFT_EYE_VERTICAL = [386, 374]  # top, bottom

# Right eye vertical bounds for IPR_y
RIGHT_EYE_VERTICAL = [159, 145]  # top, bottom

# Head pose estimation anchor points (nose tip, chin, left eye corner,
# right eye corner, left mouth corner, right mouth corner)
HEAD_POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]

# 3D model points corresponding to HEAD_POSE_LANDMARKS (generic face model)
# Units are arbitrary but proportional
HEAD_POSE_3D_POINTS = [
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye left corner
    (225.0, 170.0, -135.0),    # Right eye right corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0),   # Right mouth corner
]

# ---------------------------------------------------------------------------
# Default Thresholds
# ---------------------------------------------------------------------------

DEFAULT_EAR_THRESHOLD = 0.21
DEFAULT_IPR_X_MIN = 0.35
DEFAULT_IPR_X_MAX = 0.65
DEFAULT_IPR_Y_MIN = 0.30
DEFAULT_IPR_Y_MAX = 0.70
DEFAULT_HEAD_YAW_MAX = 30.0    # degrees
DEFAULT_HEAD_PITCH_MAX = 25.0  # degrees

# ---------------------------------------------------------------------------
# Default Timing (seconds)
# ---------------------------------------------------------------------------

DEFAULT_UNFOCUSED_TIMEOUT = 3.0
DEFAULT_EYES_CLOSED_TIMEOUT = 2.0
DEFAULT_NO_FACE_TIMEOUT = 5.0
DEFAULT_ALARM_COOLDOWN = 10.0
DEFAULT_ESCALATION_TIMEOUT = 15.0

# ---------------------------------------------------------------------------
# Camera Defaults
# ---------------------------------------------------------------------------

DEFAULT_CAMERA_DEVICE = 0
DEFAULT_FPS = 15
DEFAULT_RESOLUTION = (640, 480)

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

DEFAULT_ALARM_VOLUME = 0.8
FACE_MESH_CONFIDENCE = 0.5
LANDMARK_VISIBILITY_THRESHOLD = 0.5
MIN_HEALTHY_FPS = 10
MAX_MEMORY_MB = 500
FRAME_QUEUE_SIZE = 4
