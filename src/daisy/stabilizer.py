"""
Signal stabilization and smoothing algorithms for real-time face tracking.

Includes:
- OneEuroFilter: Adaptive low-pass filter (Casiez et al., CHI 2012)
  Smooths stationary jitter at low speeds while minimizing lag during fast movement.
- PointStabilizer: 2D coordinate stabilization with deadband.
- BoxStabilizer: Bounding box (x, y, w, h) stabilization.
- FaceTrackStabilizer: Face target + bounding box stabilization with lost-frame coasting.
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple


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
        min_cutoff: float = 1.2,
        beta: float = 0.06,
        d_cutoff: float = 1.0,
    ):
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

        alpha_d = self._smoothing_factor(dt, self.d_cutoff)
        dx = (x - self.x_prev) / dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = self._smoothing_factor(dt, cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

    def reset(self, t0: float, x0: float) -> None:
        self.x_prev = float(x0)
        self.dx_prev = 0.0
        self.t_prev = float(t0)


class PointStabilizer:
    """Stabilizes 2D coordinates (x, y) with a 1€ filter and optional deadband."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.06,
        deadband: float = 0.8,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
        self.filter_x: Optional[OneEuroFilter] = None
        self.filter_y: Optional[OneEuroFilter] = None
        self.locked_x: Optional[float] = None
        self.locked_y: Optional[float] = None

    def update(
        self,
        x: float,
        y: float,
        timestamp: Optional[float] = None,
    ) -> Tuple[float, float]:
        t = timestamp if timestamp is not None else time.time()

        if self.filter_x is None or self.filter_y is None:
            self.filter_x = OneEuroFilter(t, x, self.min_cutoff, self.beta)
            self.filter_y = OneEuroFilter(t, y, self.min_cutoff, self.beta)
            self.locked_x = x
            self.locked_y = y
            return x, y

        smooth_x = self.filter_x.update(t, x)
        smooth_y = self.filter_y.update(t, y)

        if self.deadband > 0.0 and self.locked_x is not None and self.locked_y is not None:
            if math.hypot(smooth_x - self.locked_x, smooth_y - self.locked_y) < self.deadband:
                return self.locked_x, self.locked_y
            self.locked_x = smooth_x
            self.locked_y = smooth_y

        return smooth_x, smooth_y

    def reset(self) -> None:
        self.filter_x = None
        self.filter_y = None
        self.locked_x = None
        self.locked_y = None


class BoxStabilizer:
    """Stabilizes bounding boxes (x, y, w, h) to prevent box shaking."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.06,
        deadband: float = 0.8,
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

        return (
            int(round(sx)),
            int(round(sy)),
            max(1, int(round(sw))),
            max(1, int(round(sh))),
        )

    def reset(self) -> None:
        self.pos_stabilizer.reset()
        self.size_stabilizer.reset()


class FaceTrackStabilizer:
    """
    Stabilizes target (x, y) coordinates and bounding boxes with lost-frame coasting
    across momentary detection dropouts.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.06,
        deadband: float = 0.8,
        max_lost_frames: int = 5,
    ):
        self.target_stabilizer = PointStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)
        self.box_stabilizer = BoxStabilizer(min_cutoff=min_cutoff, beta=beta, deadband=deadband)
        self.max_lost_frames = max_lost_frames

        self.lost_frames_count = 0
        self.last_target: Optional[Tuple[int, int]] = None
        self.last_bbox: Optional[Tuple[int, int, int, int]] = None
        self.last_confidence: float = 0.0

    def stabilize(
        self,
        found: bool,
        raw_x: int,
        raw_y: int,
        raw_bbox: Optional[Tuple[int, int, int, int]],
        raw_confidence: float,
        timestamp: Optional[float] = None,
    ) -> Tuple[bool, int, int, Optional[Tuple[int, int, int, int]], float]:
        """
        Stabilize tracking results.

        :return: (is_tracked, stable_x, stable_y, stable_bbox, stable_confidence)
        """
        t = timestamp if timestamp is not None else time.time()

        if found:
            self.lost_frames_count = 0
            sx, sy = self.target_stabilizer.update(float(raw_x), float(raw_y), t)
            target_x = int(round(sx))
            target_y = int(round(sy))
            stable_bbox = self.box_stabilizer.update(raw_bbox, t) if raw_bbox else None

            self.last_target = (target_x, target_y)
            self.last_bbox = stable_bbox
            self.last_confidence = raw_confidence
            return True, target_x, target_y, stable_bbox, raw_confidence

        if self.lost_frames_count < self.max_lost_frames and self.last_target is not None:
            self.lost_frames_count += 1
            decay_factor = 1.0 - (self.lost_frames_count / (self.max_lost_frames + 1))
            coasted_conf = self.last_confidence * decay_factor
            return True, self.last_target[0], self.last_target[1], self.last_bbox, coasted_conf

        self.reset()
        return False, 0, 0, None, 0.0

    def reset(self) -> None:
        self.target_stabilizer.reset()
        self.box_stabilizer.reset()
        self.lost_frames_count = 0
        self.last_target = None
        self.last_bbox = None
        self.last_confidence = 0.0
