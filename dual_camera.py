"""
Dual Camera Tracking Controller and Coordinator.
Supports:
- 1 Camera mode: Always Master and always Engaged.
- 2 Camera mode: Left and Right cameras with independent Engage / Disengage status.
- Master / Follower relationship: Follower camera automatically tracks the same subject as Master.
- Gesture-based dynamic control via DualCameraGestureRecognizer.
"""

from __future__ import annotations
import math
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

from face_tracker import FaceTracker, FaceTrackResult, SubjectTrack
from trajectory_gestures import DualCameraGestureRecognizer, GestureEvent


@dataclass
class CameraState:
    """State for a single camera stream."""
    name: str              # 'Left Camera' or 'Right Camera'
    role_key: str          # 'left' or 'right'
    is_engaged: bool = True
    is_master: bool = False
    is_single_cam: bool = False
    last_result: Optional[FaceTrackResult] = None
    last_frame: Optional[np.ndarray] = None


class DualCameraCoordinator:
    """
    Coordinates one or two camera streams, handling:
    - Independent engage/disengage states.
    - Master / Follower tracking synchronization.
    - Gesture-based control events.
    """

    def __init__(self, num_cameras: int = 2):
        self.num_cameras = num_cameras
        self.gesture_recognizer = DualCameraGestureRecognizer()
        self.notification_text: Optional[str] = None
        self.notification_color: Tuple[int, int, int] = (0, 255, 255)
        self.notification_expiry: float = 0.0

        if self.num_cameras == 1:
            # Single camera: ALWAYS MASTER and ALWAYS ENGAGED
            self.cameras: Dict[str, CameraState] = {
                "primary": CameraState(
                    name="Primary Camera",
                    role_key="primary",
                    is_engaged=True,
                    is_master=True,
                    is_single_cam=True,
                )
            }
        else:
            # Dual camera: Left and Right
            self.cameras: Dict[str, CameraState] = {
                "left": CameraState(
                    name="Left Camera",
                    role_key="left",
                    is_engaged=True,
                    is_master=False,
                    is_single_cam=False,
                ),
                "right": CameraState(
                    name="Right Camera",
                    role_key="right",
                    is_engaged=True,
                    is_master=False,
                    is_single_cam=False,
                ),
            }

    def notify(self, text: str, color: Tuple[int, int, int] = (0, 255, 255), duration_sec: float = 2.5):
        self.notification_text = text
        self.notification_color = color
        self.notification_expiry = time.time() + duration_sec

    def handle_gesture_event(self, event: GestureEvent):
        """Apply gesture actions to camera engage and master states."""
        now = time.time()

        if self.num_cameras == 1:
            # Single camera is permanently Master and permanently Engaged
            self.notify(
                "Single camera mode: Always Master & Engaged (Gesture ignored)",
                color=(200, 200, 200),
            )
            return

        action = event.action

        # --- RIGHT CAMERA ACTIONS ---
        if action == "ENGAGE_RIGHT":
            self.cameras["right"].is_engaged = True
            self.notify("RIGHT CAMERA ENGAGED", color=(0, 255, 127))

        elif action == "ENGAGE_RIGHT_MASTER":
            self.cameras["right"].is_engaged = True
            self.cameras["right"].is_master = True
            self.cameras["left"].is_master = False
            self.notify("RIGHT CAMERA ENGAGED AS MASTER", color=(0, 215, 255))

        elif action == "DISENGAGE_RIGHT":
            self.cameras["right"].is_engaged = False
            if self.cameras["right"].is_master:
                self.cameras["right"].is_master = False
                self.notify("RIGHT CAMERA (MASTER) DISENGAGED", color=(0, 140, 255))
            else:
                self.notify("RIGHT CAMERA DISENGAGED", color=(0, 140, 255))

        # --- LEFT CAMERA ACTIONS ---
        elif action == "ENGAGE_LEFT":
            self.cameras["left"].is_engaged = True
            self.notify("LEFT CAMERA ENGAGED", color=(0, 255, 127))

        elif action == "ENGAGE_LEFT_MASTER":
            self.cameras["left"].is_engaged = True
            self.cameras["left"].is_master = True
            self.cameras["right"].is_master = False
            self.notify("LEFT CAMERA ENGAGED AS MASTER", color=(0, 215, 255))

        elif action == "DISENGAGE_LEFT":
            self.cameras["left"].is_engaged = False
            if self.cameras["left"].is_master:
                self.cameras["left"].is_master = False
                self.notify("LEFT CAMERA (MASTER) DISENGAGED", color=(0, 140, 255))
            else:
                self.notify("LEFT CAMERA DISENGAGED", color=(0, 140, 255))

    def synchronize_follower(
        self,
        master_state: CameraState,
        follower_state: CameraState,
    ):
        """
        Synchronize follower camera to track the same subject as the master.
        """
        if not follower_state.is_engaged:
            return

        m_res = master_state.last_result
        f_res = follower_state.last_result
        if m_res is None or f_res is None or not m_res.found or not f_res.all_subjects:
            return

        # Target subject coordinates from master
        m_norm_x, m_norm_y = m_res.norm_x, m_res.norm_y

        # Match subject in follower frame closest to master's normalized coordinate
        best_subject: Optional[SubjectTrack] = None
        min_dist = float("inf")

        f_frame_w = follower_state.last_frame.shape[1] if follower_state.last_frame is not None else 640
        f_frame_h = follower_state.last_frame.shape[0] if follower_state.last_frame is not None else 480

        for subj in f_res.all_subjects:
            sx, sy = subj.target
            snorm_x = sx / max(1, f_frame_w)
            snorm_y = sy / max(1, f_frame_h)
            dist = math.hypot(snorm_x - m_norm_x, snorm_y - m_norm_y)
            if dist < min_dist:
                min_dist = dist
                best_subject = subj

        if best_subject is not None:
            # Synchronize follower target to this subject
            f_res.subject_id = best_subject.id
            f_res.x, f_res.y = best_subject.target
            f_res.bbox = best_subject.bbox
            f_res.confidence = best_subject.confidence
            f_res.is_locked = True  # Locked to master's target

    def process_frames(
        self,
        frame_dict: Dict[str, np.ndarray],
        tracker_dict: Dict[str, FaceTracker],
        timestamp: Optional[float] = None,
    ) -> Dict[str, Tuple[np.ndarray, FaceTrackResult]]:
        """
        Process incoming frame(s), run gesture recognition, apply master synchronization,
        and render individual camera HUDs.
        """
        now = timestamp if timestamp is not None else time.time()
        results: Dict[str, Tuple[np.ndarray, FaceTrackResult]] = {}

        # 1. Process each camera stream through its tracker
        for role_key, cam_state in self.cameras.items():
            frame = frame_dict.get(role_key)
            tracker = tracker_dict.get(role_key)
            if frame is None or tracker is None:
                continue

            cam_state.last_frame = frame
            # If camera is disengaged: still perform lightweight detection for standby or skip
            track_result = tracker.track(frame, timestamp=now)
            cam_state.last_result = track_result

        # 2. Extract hands from active/engaged camera to evaluate control gestures
        # Prefer master camera or left camera for gesture evaluation
        gesture_cam_key = "primary" if self.num_cameras == 1 else ("left" if self.cameras["left"].is_engaged else "right")
        eval_cam = self.cameras.get(gesture_cam_key) or list(self.cameras.values())[0]

        if eval_cam.last_result is not None:
            res = eval_cam.last_result
            r_hand_pt, l_hand_pt = None, None

            # Map detected hands to right and left based on person's body
            if res.hands:
                fcx = res.bbox[0] + res.bbox[2] // 2 if res.bbox else (eval_cam.last_frame.shape[1] // 2 if eval_cam.last_frame is not None else 320)
                for h in res.hands:
                    # In mirrored view: person's right hand is on screen right (x > fcx)
                    if h.center[0] >= fcx:
                        r_hand_pt = h.center
                    else:
                        l_hand_pt = h.center

            event = self.gesture_recognizer.update(
                right_hand_pt=r_hand_pt,
                left_hand_pt=l_hand_pt,
                face_bbox=res.bbox,
                timestamp=now,
            )
            if event is not None:
                self.handle_gesture_event(event)

        # 3. Master / Follower Target Synchronization
        if self.num_cameras > 1:
            master_key = None
            follower_key = None
            if self.cameras["left"].is_master:
                master_key = "left"
                follower_key = "right"
            elif self.cameras["right"].is_master:
                master_key = "right"
                follower_key = "left"

            if master_key and follower_key:
                self.synchronize_follower(
                    master_state=self.cameras[master_key],
                    follower_state=self.cameras[follower_key],
                )

        # 4. Render Annotations & Overlays for each camera
        for role_key, cam_state in self.cameras.items():
            frame = cam_state.last_frame
            tracker = tracker_dict[role_key]
            res = cam_state.last_result

            if frame is None or res is None:
                continue

            if not cam_state.is_engaged:
                # Render Desaturated Standby Frame for Disengaged Camera
                annotated = self._render_disengaged_overlay(frame, cam_state)
            else:
                annotated = tracker.draw_pointer(frame, res)
                # Overlay Camera Role Badge (Master / Follower / Standalone)
                self._draw_camera_role_badge(annotated, cam_state)
                # Draw hand motion trails
                self.gesture_recognizer.draw_trails(annotated)

            results[role_key] = (annotated, res)

        return results

    def _render_disengaged_overlay(self, frame: np.ndarray, state: CameraState) -> np.ndarray:
        """Create a desaturated standby screen for disengaged cameras."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dimmed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        dimmed = cv2.multiply(dimmed, np.array([0.45, 0.45, 0.45]))

        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2

        # Standby Box
        box_w, box_h = 360, 110
        cv2.rectangle(
            dimmed,
            (cx - box_w // 2, cy - box_h // 2),
            (cx + box_w // 2, cy + box_h // 2),
            (25, 25, 25),
            -1,
        )
        cv2.rectangle(
            dimmed,
            (cx - box_w // 2, cy - box_h // 2),
            (cx + box_w // 2, cy + box_h // 2),
            (0, 140, 255),
            2,
        )

        title = f"{state.name.upper()} [DISENGAGED]"
        cv2.putText(
            dimmed,
            title,
            (cx - box_w // 2 + 20, cy - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )

        hint = (
            "Gesture: Move right hand UP then RIGHT"
            if state.role_key == "right"
            else "Gesture: Move left hand UP then LEFT"
        )
        cv2.putText(
            dimmed,
            hint,
            (cx - box_w // 2 + 15, cy + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            dimmed,
            "to ENGAGE camera",
            (cx - box_w // 2 + 15, cy + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        return dimmed

    def _draw_camera_role_badge(self, img: np.ndarray, state: CameraState):
        """Draw top banner with camera identity, role (Master/Follower), and engage status."""
        h, w, _ = img.shape
        x0 = w - 240
        y0 = 15

        if state.is_single_cam:
            badge_text = "CAMERA 1: MASTER [ENGAGED]"
            badge_color = (0, 255, 127)
        elif state.is_master:
            badge_text = f"{state.name.upper()}: MASTER"
            badge_color = (0, 215, 255)
        elif any(c.is_master for c in self.cameras.values()):
            badge_text = f"{state.name.upper()}: FOLLOWER"
            badge_color = (255, 200, 0)
        else:
            badge_text = f"{state.name.upper()}: ENGAGED"
            badge_color = (0, 255, 127)

        cv2.rectangle(img, (x0 - 5, y0 - 5), (w - 15, y0 + 26), (20, 20, 20), -1)
        cv2.rectangle(img, (x0 - 5, y0 - 5), (w - 15, y0 + 26), badge_color, 1)
        cv2.putText(
            img,
            badge_text,
            (x0 + 5, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            badge_color,
            1,
            cv2.LINE_AA,
        )

    def render_side_by_side(
        self,
        annotated_dict: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Compose a unified side-by-side split screen for dual camera feeds."""
        if self.num_cameras == 1 or "primary" in annotated_dict:
            img = list(annotated_dict.values())[0]
            self._render_global_notification(img)
            return img

        img_l = annotated_dict.get("left")
        img_r = annotated_dict.get("right")

        if img_l is None and img_r is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        if img_l is None:
            return img_r
        if img_r is None:
            return img_l

        # Match heights
        h = max(img_l.shape[0], img_r.shape[0])
        w_l = int(img_l.shape[1] * (h / img_l.shape[0]))
        w_r = int(img_r.shape[1] * (h / img_r.shape[0]))

        res_l = cv2.resize(img_l, (w_l, h))
        res_r = cv2.resize(img_r, (w_r, h))

        # Horizontal stack with divider line
        divider = np.zeros((h, 4, 3), dtype=np.uint8)
        divider[:, :] = (0, 215, 255)

        composite = np.hstack([res_l, divider, res_r])
        self._render_global_notification(composite)
        return composite

    def _render_global_notification(self, img: np.ndarray):
        """Render animated notification banner for gesture events."""
        now = time.time()
        if self.notification_text and now < self.notification_expiry:
            h, w, _ = img.shape
            banner_w = min(w - 40, 620)
            banner_h = 42
            bx = (w - banner_w) // 2
            by = h - 60

            cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), (15, 15, 15), -1)
            cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), self.notification_color, 2)
            cv2.putText(
                img,
                f"GESTURE: {self.notification_text}",
                (bx + 15, by + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                self.notification_color,
                2,
                cv2.LINE_AA,
            )
