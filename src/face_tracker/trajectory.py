"""
Trajectory and Dynamic Gesture Recognition for Camera Control.

Gestures:
1. Right Hand moves UP then RIGHT (L-shape):
   - Alone -> Engage Right Camera.
   - With Left Hand held up still -> Engage Right Camera as MASTER.
2. Right Hand moves in counter-clockwise circle (person's perspective, clockwise to camera):
   - -> Disengage Right Camera.
3. Left Hand moves UP then LEFT (mirror L-shape):
   - Alone -> Engage Left Camera.
   - With Right Hand held up still -> Engage Left Camera as MASTER.
4. Left Hand moves in clockwise circle (person's perspective, counter-clockwise to camera):
   - -> Disengage Left Camera.
"""

from __future__ import annotations
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GestureEvent:
    """Represents a recognized dynamic camera control gesture."""
    action: str        # 'ENGAGE_RIGHT', 'ENGAGE_RIGHT_MASTER', 'DISENGAGE_RIGHT',
                       # 'ENGAGE_LEFT', 'ENGAGE_LEFT_MASTER', 'DISENGAGE_LEFT'
    hand: str          # 'right' or 'left'
    is_master: bool
    timestamp: float
    description: str


class HandTrajectory:
    """Records the movement path of a hand over time and analyzes trajectory patterns."""

    def __init__(self, max_history_sec: float = 1.2, cooldown_sec: float = 1.0):
        self.max_history_sec = max_history_sec
        self.cooldown_sec = cooldown_sec
        self.points: Deque[Tuple[float, float, float]] = deque()  # (x, y, timestamp)
        self.last_triggered_time: float = -999.0

    def add_point(self, x: float, y: float, timestamp: Optional[float] = None):
        t = timestamp if timestamp is not None else time.time()
        self.points.append((float(x), float(y), t))
        self._prune(t)

    def _prune(self, current_time: float):
        cutoff = current_time - self.max_history_sec
        while self.points and self.points[0][2] < cutoff:
            self.points.popleft()

    def clear(self):
        self.points.clear()

    def is_in_cooldown(self, current_time: float) -> bool:
        return (current_time - self.last_triggered_time) < self.cooldown_sec

    def trigger(self, current_time: float):
        self.last_triggered_time = current_time
        self.clear()

    def is_held_still(
        self,
        chest_y: float,
        current_time: float,
        duration: float = 0.45,
        max_movement: float = 30.0,
    ) -> bool:
        """
        Check if the hand is held elevated above chest level and virtually still.
        """
        if not self.points:
            return False

        # Gather points within duration
        cutoff = current_time - duration
        recent = [p for p in self.points if p[2] >= cutoff]
        if len(recent) < 6:
            return False

        # Must be elevated (above chest level)
        if any(p[1] > chest_y for p in recent):
            return False

        # Must not move significantly
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        total_disp = math.hypot(dx, dy)

        return total_disp <= max_movement

    def detect_l_shape(
        self,
        direction: str,  # 'right' or 'left'
        current_time: float,
        min_leg_dist: float = 32.0,
        min_duration: float = 0.25,
    ) -> bool:
        """
        Detects an L-shape movement:
        - Segment 1: Hand moves UP (decreasing y).
        - Segment 2: Hand moves HORIZONTALLY to the specified direction (RIGHT or LEFT).
        """
        if len(self.points) < 8:
            return False

        duration = self.points[-1][2] - self.points[0][2]
        if duration < min_duration:
            return False

        pts = list(self.points)
        ys = [p[1] for p in pts]

        # The corner of the L is the highest elevation point (minimum y)
        peak_idx = int(np.argmin(ys))
        # Peak must not be at the very start or end
        if peak_idx < 3 or peak_idx > len(pts) - 4:
            return False

        p_start = pts[0]
        p_peak = pts[peak_idx]
        p_end = pts[-1]

        # 1. First leg: Upward movement
        up_dist = p_start[1] - p_peak[1]
        if up_dist < min_leg_dist:
            return False

        # Vertical dominance in first leg (straight upward stroke, not curved diagonal arc)
        x_drift_first = abs(p_peak[0] - p_start[0])
        if x_drift_first > up_dist * 0.55:
            return False

        # 2. Second leg: Horizontal movement
        horiz_dist = p_end[0] - p_peak[0]
        if direction == "right":
            if horiz_dist < min_leg_dist:
                return False
        elif direction == "left":
            if horiz_dist > -min_leg_dist:
                return False
        else:
            return False

        # End point must remain near the elevated level (not plunge back down like a circle)
        y_plunge = p_end[1] - p_peak[1]
        if y_plunge > min_leg_dist * 0.65:
            return False

        # Horizontal dominance in second leg
        if abs(horiz_dist) < abs(y_plunge) * 1.2:
            return False

        return True

    def detect_circle(
        self,
        expected_camera_direction: str,  # 'clockwise' or 'counter_clockwise'
        current_time: float,
        min_radius: float = 16.0,
        min_sweep: float = 1.35 * math.pi,  # ~245 to 360 degrees
        min_duration: float = 0.35,
    ) -> bool:
        """
        Detects circular motion with total angular sweep in screen coordinates.
        """
        if len(self.points) < 12:
            return False

        duration = self.points[-1][2] - self.points[0][2]
        if duration < min_duration:
            return False

        pts = list(self.points)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        cx = float(np.mean(xs))
        cy = float(np.mean(ys))

        radii = [math.hypot(x - cx, y - cy) for x, y in zip(xs, ys)]
        mean_r = float(np.mean(radii))
        if mean_r < min_radius:
            return False

        # Check circularity (not a flat line)
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if min(w, h) < min_radius * 1.3 or max(w, h) / max(1, min(w, h)) > 2.8:
            return False

        # Calculate cumulative angle unwrapped
        total_angle = 0.0
        prev_angle = math.atan2(ys[0] - cy, xs[0] - cx)

        for x, y in zip(xs[1:], ys[1:]):
            curr_angle = math.atan2(y - cy, x - cx)
            diff = curr_angle - prev_angle
            while diff > math.pi:
                diff -= 2 * math.pi
            while diff < -math.pi:
                diff += 2 * math.pi
            total_angle += diff
            prev_angle = curr_angle

        if expected_camera_direction == "clockwise" and total_angle >= min_sweep:
            return True
        elif expected_camera_direction == "counter_clockwise" and total_angle <= -min_sweep:
            return True

        return False


class DualCameraGestureRecognizer:
    """
    Coordinates hand trajectories and recognizes dual camera control gestures.
    """

    def __init__(self, cooldown_sec: float = 1.0):
        self.right_trajectory = HandTrajectory(cooldown_sec=cooldown_sec)
        self.left_trajectory = HandTrajectory(cooldown_sec=cooldown_sec)
        self.last_event: Optional[GestureEvent] = None

    def update(
        self,
        right_hand_pt: Optional[Tuple[float, float]],
        left_hand_pt: Optional[Tuple[float, float]],
        face_bbox: Optional[Tuple[int, int, int, int]],
        timestamp: Optional[float] = None,
    ) -> Optional[GestureEvent]:
        """
        Feed current frame's detected hand positions and recognize camera gestures.

        :param right_hand_pt: (x, y) center of right hand (person's right, screen's right if mirrored).
        :param left_hand_pt: (x, y) center of left hand.
        :param face_bbox: Primary subject's face bounding box (fx, fy, fw, fh).
        :param timestamp: Frame timestamp in seconds.
        :return: GestureEvent if a gesture was triggered, else None.
        """
        now = timestamp if timestamp is not None else time.time()

        if right_hand_pt is not None:
            self.right_trajectory.add_point(right_hand_pt[0], right_hand_pt[1], now)

        if left_hand_pt is not None:
            self.left_trajectory.add_point(left_hand_pt[0], left_hand_pt[1], now)

        chest_y = float(face_bbox[1] + face_bbox[3] * 1.5) if face_bbox else 9999.0

        # -------------------------------------------------------------
        # 1. EVALUATE RIGHT HAND GESTURES (Controls Right Camera)
        # -------------------------------------------------------------
        if not self.right_trajectory.is_in_cooldown(now):
            # Check Disengage first: Counter-clockwise circle (person) = Clockwise (camera)
            if self.right_trajectory.detect_circle(expected_camera_direction="clockwise", current_time=now):
                self.right_trajectory.trigger(now)
                desc = "Right Camera DISENGAGED (Right Hand Circle)"
                event = GestureEvent(action="DISENGAGE_RIGHT", hand="right", is_master=False, timestamp=now, description=desc)
                self.last_event = event
                return event

            # Check L-Shape: UP then RIGHT
            if self.right_trajectory.detect_l_shape(direction="right", current_time=now):
                # Check if Left Hand is held up still -> MASTER
                is_master = self.left_trajectory.is_held_still(chest_y=chest_y, current_time=now)
                self.right_trajectory.trigger(now)
                self.left_trajectory.clear()

                action = "ENGAGE_RIGHT_MASTER" if is_master else "ENGAGE_RIGHT"
                desc = (
                    "Right Camera ENGAGED as MASTER (Left Hand Held Still)"
                    if is_master
                    else "Right Camera ENGAGED (Right Hand L-Stroke)"
                )
                event = GestureEvent(action=action, hand="right", is_master=is_master, timestamp=now, description=desc)
                self.last_event = event
                return event

        # -------------------------------------------------------------
        # 2. EVALUATE LEFT HAND GESTURES (Controls Left Camera)
        # -------------------------------------------------------------
        if not self.left_trajectory.is_in_cooldown(now):
            # Check Disengage first: Clockwise circle (person) = Counter-Clockwise (camera)
            if self.left_trajectory.detect_circle(expected_camera_direction="counter_clockwise", current_time=now):
                self.left_trajectory.trigger(now)
                desc = "Left Camera DISENGAGED (Left Hand Circle)"
                event = GestureEvent(action="DISENGAGE_LEFT", hand="left", is_master=False, timestamp=now, description=desc)
                self.last_event = event
                return event

            # Check Mirror L-Shape: UP then LEFT
            if self.left_trajectory.detect_l_shape(direction="left", current_time=now):
                # Check if Right Hand is held up still -> MASTER
                is_master = self.right_trajectory.is_held_still(chest_y=chest_y, current_time=now)
                self.left_trajectory.trigger(now)
                self.right_trajectory.clear()

                action = "ENGAGE_LEFT_MASTER" if is_master else "ENGAGE_LEFT"
                desc = (
                    "Left Camera ENGAGED as MASTER (Right Hand Held Still)"
                    if is_master
                    else "Left Camera ENGAGED (Left Hand Mirror L-Stroke)"
                )
                event = GestureEvent(action=action, hand="left", is_master=is_master, timestamp=now, description=desc)
                self.last_event = event
                return event

        return None

    def draw_trails(self, img: np.ndarray, color_r=(0, 200, 255), color_l=(255, 150, 0)):
        """Renders subtle motion trails for visual feedback on hand strokes."""
        now = time.time()
        for traj, col in [(self.right_trajectory, color_r), (self.left_trajectory, color_l)]:
            pts = list(traj.points)
            if len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                age = now - pts[i][2]
                alpha = max(0.1, 1.0 - (age / traj.max_history_sec))
                pt1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                pt2 = (int(pts[i][0]), int(pts[i][1]))
                thick = max(1, int(3 * alpha))
                cv2.line(img, pt1, pt2, col, thick, cv2.LINE_AA)
