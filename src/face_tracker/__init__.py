"""
MediaPipe Face Tracker & Targeting System.
Real-time multi-subject face tracking, 1€ stabilization, gesture-based subject locking,
and dual-camera master/follower coordination.
"""

from .tracker import (
    FaceTracker,
    FaceTrackResult,
    SubjectTrack,
    ensure_face_model_exists,
    ensure_model_exists,
)
from .stabilizer import (
    OneEuroFilter,
    PointStabilizer,
    BoxStabilizer,
    FaceTrackStabilizer,
    STABILIZER_PRESETS,
)
from .gesture_lock import (
    HandDetector,
    GestureLockManager,
    HandInfo,
    ensure_hand_model_exists,
)
from .trajectory import (
    HandTrajectory,
    DualCameraGestureRecognizer,
    GestureEvent,
)
from .reid import AppearanceReID
from .dual_camera import (
    DualCameraCoordinator,
    CameraState,
)

__version__ = "0.1.0"

__all__ = [
    "FaceTracker",
    "FaceTrackResult",
    "SubjectTrack",
    "ensure_face_model_exists",
    "ensure_model_exists",
    "OneEuroFilter",
    "PointStabilizer",
    "BoxStabilizer",
    "FaceTrackStabilizer",
    "STABILIZER_PRESETS",
    "HandDetector",
    "GestureLockManager",
    "HandInfo",
    "ensure_hand_model_exists",
    "HandTrajectory",
    "DualCameraGestureRecognizer",
    "GestureEvent",
    "AppearanceReID",
    "DualCameraCoordinator",
    "CameraState",
    "__version__",
]
