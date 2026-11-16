"""
Minimal OpenCV overlay rendering for Daisy face tracking results.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import FaceTrackResult


def draw_pointer(
    frame: np.ndarray,
    result: FaceTrackResult,
    show_bbox: bool = True,
    show_target: bool = True,
) -> np.ndarray:
    """Render minimal bounding box(es) and face center target point on a copy of frame."""
    annotated = frame.copy()
    if not result.found:
        return annotated

    if show_bbox:
        for subject in result.all_subjects:
            is_primary = subject.id == result.subject_id
            bx, by, bw, bh = subject.bbox
            color = (0, 255, 127) if is_primary else (130, 130, 130)
            thickness = 2 if is_primary else 1
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, thickness, cv2.LINE_AA)

    if show_target:
        tx, ty = result.x, result.y
        cv2.circle(annotated, (tx, ty), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated, (tx, ty), 9, (0, 255, 255), 1, cv2.LINE_AA)

    return annotated
