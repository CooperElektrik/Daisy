"""
Core data types for Daisy face detection and tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from .stabilizer import FaceTrackStabilizer

BBox = Tuple[int, int, int, int]
Point = Tuple[int, int]


@dataclass(frozen=True)
class Detection:
    """Single raw face detection in pixel coordinates."""

    bbox: BBox
    confidence: float


@dataclass
class SubjectTrack:
    """State for an individually tracked subject across frames."""

    id: int
    bbox: BBox
    target: Point
    confidence: float
    stabilizer: FaceTrackStabilizer
    lost_frames: int = 0
    is_coasting: bool = False


@dataclass
class FaceTrackResult:
    """Encapsulates face tracking results for a single frame."""

    found: bool = False
    x: int = 0
    y: int = 0
    norm_x: float = 0.0
    norm_y: float = 0.0
    bbox: Optional[BBox] = None
    confidence: float = 0.0
    is_coasting: bool = False
    subject_id: Optional[int] = None
    all_subjects: List[SubjectTrack] = field(default_factory=list)
