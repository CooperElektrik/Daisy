"""
Visual Re-Identification (Re-ID) module for Cross-Camera Tracking.
Extracts normalized HSV color appearance signatures from face and torso regions,
enabling robust subject matching across different camera viewpoints.
"""

from __future__ import annotations
from typing import Optional, Tuple
import cv2
import numpy as np


class AppearanceReID:
    """Extracts and compares visual appearance signatures for cross-camera tracking."""

    def __init__(
        self,
        h_bins: int = 16,
        s_bins: int = 8,
        similarity_threshold: float = 0.65,
    ):
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.similarity_threshold = similarity_threshold

    def extract_signature(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        """
        Extract a normalized color appearance histogram from the face and upper torso.

        :param frame: BGR NumPy frame.
        :param bbox: Face bounding box (x, y, w, h).
        :return: 1D normalized NumPy feature array, or None if invalid crop.
        """
        h, w, _ = frame.shape
        bx, by, bw, bh = bbox

        if bw < 10 or bh < 10:
            return None

        # 1. Face region crop
        fx1, fy1 = max(0, bx), max(0, by)
        fx2, fy2 = min(w, bx + bw), min(h, by + bh)
        if fx2 <= fx1 or fy2 <= fy1:
            return None
        face_crop = frame[fy1:fy2, fx1:fx2]

        # 2. Upper torso / clothing crop directly below face
        tx1 = max(0, bx - int(bw * 0.25))
        tx2 = min(w, bx + int(bw * 1.25))
        ty1 = min(h, by + bh)
        ty2 = min(h, by + int(bh * 2.5))

        if ty2 > ty1 + 10 and tx2 > tx1 + 10:
            torso_crop = frame[ty1:ty2, tx1:tx2]
        else:
            torso_crop = face_crop

        # 3. Convert to HSV color space
        hsv_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
        hsv_torso = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2HSV)

        # 4. Compute 2D Hue-Saturation histograms
        hist_face = cv2.calcHist(
            [hsv_face], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256]
        )
        hist_torso = cv2.calcHist(
            [hsv_torso], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256]
        )

        # 5. Normalize histograms
        cv2.normalize(hist_face, hist_face, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_torso, hist_torso, 0, 1, cv2.NORM_MINMAX)

        signature = np.concatenate([hist_face.flatten(), hist_torso.flatten()]).astype(np.float32)
        norm = np.linalg.norm(signature)
        if norm > 0:
            signature = signature / norm

        return signature

    def compare(self, sig1: np.ndarray, sig2: np.ndarray) -> float:
        """
        Compute similarity score between two appearance signatures in [0.0, 1.0].
        Uses Bhattacharyya distance where distance 0.0 -> similarity 1.0.
        """
        if sig1 is None or sig2 is None or len(sig1) != len(sig2):
            return 0.0

        d = cv2.compareHist(sig1, sig2, cv2.HISTCMP_BHATTACHARYYA)
        similarity = max(0.0, min(1.0, 1.0 - d))
        return float(similarity)

    def is_match(self, sig1: np.ndarray, sig2: np.ndarray) -> Tuple[bool, float]:
        """Check if two signatures match above the threshold."""
        score = self.compare(sig1, sig2)
        return (score >= self.similarity_threshold, score)
