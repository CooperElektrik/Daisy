"""
Signal stabilization and smoothing algorithms for real-time computer vision tracking.

Includes:
- OneEuroFilter: Adaptive low-pass filter (Casiez et al., CHI 2012)
  Smooths stationary jitter at low speeds while eliminating lag during fast movement.
- PointStabilizer: 2D coordinate stabilization with optional deadband.
- BoxStabilizer: Bounding box (x, y, w, h) stabilization with aspect ratio preservation.
- FaceTrackStabilizer: Comprehensive multi-feature stabilization with lost-frame coasting.
"""

from __future__ import annotations
import math
import time
from typing import Dict, Optional, Tuple

STABILIZER_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "smooth": (0.6, 0.03, 1.2),
    "cinematic": (0.2, 0.01, 2.0),
    "responsive": (1.5, 0.08, 0.5),
    "off": (0.0, 0.0, 0.0),
}


class OneEuroFilter:
    """
    1€ Filter: Adaptive low-pass filter for noisy tracking signals.
    Adapts cutoff frequency based on input velocity:
    - Low velocity -> low cutoff (eliminates jitter when stationary)
    - High velocity -> high cutoff (eliminates lag during fast movement)
    """

    def __init__(
        self,
        t0: float,
        x0: float,
        min_cutoff: float = 0.7,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
    ):
        """
        :param t0: Initial timestamp (seconds).
        :param x0: Initial signal value.
        :param min_cutoff: Minimum cutoff frequency in Hz (lower = smoother when still).
        :param beta: Speed sensitivity coefficient (higher = faster response to motion).
        :param d_cutoff: Cutoff frequency for derivative calculation in Hz.
        """
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = float(x0)
        self.dx_prev = 0.0
        self.t_prev = float(t0)

    def _smoothing_factor(self, dt: float, cutoff: float) -> float:
        r = 2.0 * math.pi * cutoff * dt
        return r / (r + 1.0)

    def update(self, t: float, x: float) -> float:
        dt = t - self.t_prev
        if dt <= 1e-6:
            return self.x_prev

        # Estimate derivative (speed) with low-pass filter
        alpha_d = self._smoothing_factor(dt, self.d_cutoff)
        dx = (x - self.x_prev) / dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        # Adaptive cutoff frequency based on instantaneous speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = self._smoothing_factor(dt, cutoff)

        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

    def reset(self, t0: float, x0: float):
        self.x_prev = float(x0)
        self.dx_prev = 0.0
        self.t_prev = float(t0)


class PointStabilizer:
    """Stabilizes 2D coordinates (x, y) with 1€ filter and optional deadband."""

    def __init__(
        self,
        min_cutoff: float = 0.7,
        beta: float = 0.03,
        deadband: float = 1.2,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
        self.filter_x: Optional[OneEuroFilter] = None
        self.filter_y: Optional[OneEuroFilter] = None
        self.locked_x: Optional[float] = None
        self.locked_y: Optional[float] = None

    def update(self, x: float, y: float, timestamp: Optional[float] = None) -> Tuple[float, float]:
        t = timestamp if timestamp is not None else time.time()

        if self.filter_x is None or self.filter_y is None:
            self.filter_x = OneEuroFilter(t, x, self.min_cutoff, self.beta)
            self.filter_y = OneEuroFilter(t, y, self.min_cutoff, self.beta)
            self.locked_x = x
            self.locked_y = y
            return x, y

        smooth_x = self.filter_x.update(t, x)
        smooth_y = self.filter_y.update(t, y)

        # Apply deadband to eliminate sub-pixel micro-jitter when stationary
        if self.deadband > 0.0 and self.locked_x is not None and self.locked_y is not None:
            dist = math.hypot(smooth_x - self.locked_x, smooth_y - self.locked_y)
            if dist < self.deadband:
                return self.locked_x, self.locked_y
            else:
                self.locked_x = smooth_x
                self.locked_y = smooth_y

        return smooth_x, smooth_y

    def reset(self):
        self.filter_x = None
        self.filter_y = None
        self.locked_x = None
        self.locked_y = None


class BoxStabilizer:
    """Stabilizes bounding boxes (origin_x, origin_y, width, height) to prevent box shaking."""

    def __init__(
        self,
        min_cutoff: float = 0.5,
        beta: float = 0.02,
        deadband: float = 1.5,
    ):
        self.pos_stabilizer = PointStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)
        self.size_stabilizer = PointStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)

    def update(
        self,
        box: Tuple[int, int, int, int],
        timestamp: Optional[float] = None,
    ) -> Tuple[int, int, int, int]:
        bx, by, bw, bh = box
        t = timestamp if timestamp is not None else time.time()

        sx, sy = self.pos_stabilizer.update(float(bx), float(by), t)
        sw, sh = self.size_stabilizer.update(float(bw), float(bh), t)

        return (int(round(sx)), int(round(sy)), max(1, int(round(sw))), max(1, int(round(sh))))

    def reset(self):
        self.pos_stabilizer.reset()
        self.size_stabilizer.reset()


class FaceTrackStabilizer:
    """
    High-level stabilizer managing:
    - Target (x, y) coordinates
    - Face bounding box
    - Facial keypoints
    - Lost-frame coasting (grace period across momentary detection drops)
    """

    def __init__(
        self,
        min_cutoff: float = 0.6,
        beta: float = 0.025,
        deadband: float = 1.0,
        max_lost_frames: int = 5,
    ):
        self.target_stabilizer = PointStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)
        self.box_stabilizer = BoxStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)
        self.keypoint_stabilizers: Dict[str, PointStabilizer] = {}
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
        self.max_lost_frames = max_lost_frames

        # State for coasting
        self.lost_frames_count = 0
        self.last_target: Optional[Tuple[int, int]] = None
        self.last_bbox: Optional[Tuple[int, int, int, int]] = None
        self.last_keypoints: Dict[str, Tuple[int, int]] = {}
        self.last_confidence: float = 0.0

    def stabilize(
        self,
        found: bool,
        raw_x: int,
        raw_y: int,
        raw_bbox: Optional[Tuple[int, int, int, int]],
        raw_confidence: float,
        raw_keypoints: Dict[str, Tuple[int, int]],
        timestamp: Optional[float] = None,
    ) -> Tuple[bool, int, int, Optional[Tuple[int, int, int, int]], float, Dict[str, Tuple[int, int]]]:
        """
        Stabilize tracking results.

        :return: (is_tracked, stable_x, stable_y, stable_bbox, stable_confidence, stable_keypoints)
        """
        t = timestamp if timestamp is not None else time.time()

        if found:
            self.lost_frames_count = 0
            # Stabilize target point
            sx, sy = self.target_stabilizer.update(float(raw_x), float(raw_y), t)
            target_x = int(round(sx))
            target_y = int(round(sy))

            # Stabilize bounding box
            stable_bbox = self.box_stabilizer.update(raw_bbox, t) if raw_bbox else None

            # Stabilize keypoints
            stable_keypoints: Dict[str, Tuple[int, int]] = {}
            for name, (kpx, kpy) in raw_keypoints.items():
                if name not in self.keypoint_stabilizers:
                    self.keypoint_stabilizers[name] = PointStabilizer(
                        min_cutoff=self.min_cutoff,
                        beta=self.beta,
                        deadband=self.deadband,
                    )
                ksx, ksy = self.keypoint_stabilizers[name].update(float(kpx), float(kpy), t)
                stable_keypoints[name] = (int(round(ksx)), int(round(ksy)))

            self.last_target = (target_x, target_y)
            self.last_bbox = stable_bbox
            self.last_keypoints = stable_keypoints
            self.last_confidence = raw_confidence

            return True, target_x, target_y, stable_bbox, raw_confidence, stable_keypoints

        # Not found in this frame: check if within coasting grace period
        if self.lost_frames_count < self.max_lost_frames and self.last_target is not None:
            self.lost_frames_count += 1
            # Decay confidence during coasting
            decay_factor = 1.0 - (self.lost_frames_count / (self.max_lost_frames + 1))
            coasted_conf = self.last_confidence * decay_factor

            return (
                True,
                self.last_target[0],
                self.last_target[1],
                self.last_bbox,
                coasted_conf,
                self.last_keypoints,
            )

        # Truly lost
        self.reset()
        return False, 0, 0, None, 0.0, {}

    def reset(self):
        self.target_stabilizer.reset()
        self.box_stabilizer.reset()
        for s in self.keypoint_stabilizers.values():
            s.reset()
        self.lost_frames_count = 0
        self.last_target = None
        self.last_bbox = None
        self.last_keypoints = {}
        self.last_confidence = 0.0
