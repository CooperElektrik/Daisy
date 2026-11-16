"""
Daisy: Real-time face tracking and (x, y) coordinate pointer using MediaPipe.
"""

from __future__ import annotations

from typing import Any

from .stabilizer import (
    BoxStabilizer,
    FaceTrackStabilizer,
    OneEuroFilter,
    PointStabilizer,
)
from .types import (
    Detection,
    FaceTrackResult,
    SubjectTrack,
)

__version__ = "0.1.0"

_LAZY_IMPORTS = {
    "draw_pointer": (".overlay", "draw_pointer"),
    "FaceTracker": (".tracker", "FaceTracker"),
    "ensure_face_model_exists": (".tracker", "ensure_face_model_exists"),
}

__all__ = [
    "Detection",
    "FaceTracker",
    "FaceTrackResult",
    "SubjectTrack",
    "draw_pointer",
    "ensure_face_model_exists",
    "OneEuroFilter",
    "PointStabilizer",
    "BoxStabilizer",
    "FaceTrackStabilizer",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_IMPORTS:
        module_name, attr_name = _LAZY_IMPORTS[name]
        module = __import__(f"{__name__}{module_name}", fromlist=[attr_name])
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
