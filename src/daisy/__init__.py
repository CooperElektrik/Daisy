"""
Daisy: Real-time face tracking and (x, y) coordinate pointer using MediaPipe.
"""

from .stabilizer import (
    BoxStabilizer,
    FaceTrackStabilizer,
    OneEuroFilter,
    PointStabilizer,
)
from .tracker import (
    FaceTracker,
    FaceTrackResult,
    SubjectTrack,
    ensure_face_model_exists,
)

__version__ = "0.1.0"

__all__ = [
    "FaceTracker",
    "FaceTrackResult",
    "SubjectTrack",
    "ensure_face_model_exists",
    "OneEuroFilter",
    "PointStabilizer",
    "BoxStabilizer",
    "FaceTrackStabilizer",
    "__version__",
]
