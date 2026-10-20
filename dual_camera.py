"""
Dual Camera Tracking Controller and Coordinator with Cross-Camera Visual Re-ID
and Automatic Master Handoff.

Supports:
- 1 Camera mode: Always Master and always Engaged.
- 2 Camera mode: Left and Right cameras with independent Engage / Disengage status.
- Master / Follower relationship with Visual Re-ID (HSV color appearance matching).
- Automatic Master Handoff: When the subject exits the Master's FoV but enters/is in
  the Follower's FoV, the Follower automatically promotes to Master.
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
from reid import AppearanceReID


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
    - Master / Follower tracking synchronization via Visual Re-ID.
    - Automatic Master Handoff when subject moves between camera FoVs.
    - Gesture-based control events.
    """

    def __init__(self, num_cameras: int = 2):
        self.num_cameras = num_cameras
        self.gesture_recognizer = DualCameraGestureRecognizer()
        self.notification_text: Optional[str] = None
        self.notification_color: Tuple[int, int, int] = (0, 255, 255)
        self.notification_expiry: float = 0.0

        # Visual Re-ID & Handoff State
        self.reid = AppearanceReID(similarity_threshold=0.60)
        self.target_signature: Optional[np.ndarray] = None
        self.target_signature_expiry: float = 0.0
        self.last_handoff_time: float = -999.0
        self.handoff_cooldown_sec: float = 1.0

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

    def synchronize_and_handoff(
        self,
        master_state: CameraState,
        follower_state: CameraState,
        current_time: float,
    ):
        """
        1. When Master has visual lock: Extract appearance signature and sync Follower target.
        2. When Master LOSES visual lock (subject moves out of Master FoV):
           Follower identifies the subject via stored signature and AUTOMATICALLY PROMOTES TO MASTER.
        """
        m_res = master_state.last_result
        f_res = follower_state.last_result
        m_frame = master_state.last_frame
        f_frame = follower_state.last_frame

        # CASE 1: Master has active visual lock on the subject
        if m_res is not None and m_res.found and m_res.bbox and m_frame is not None:
            # Update target visual appearance signature
            sig = self.reid.extract_signature(m_frame, m_res.bbox)
            if sig is not None:
                self.target_signature = sig
                self.target_signature_expiry = current_time + 6.0  # Buffer persists across transitions

            # Synchronize Follower target to this subject
            if follower_state.is_engaged and f_res is not None and f_res.all_subjects and f_frame is not None:
                best_subject: Optional[SubjectTrack] = None
                best_similarity = 0.0

                # 1. Match via visual appearance signature
                for subj in f_res.all_subjects:
                    subj_sig = self.reid.extract_signature(f_frame, subj.bbox)
                    if subj_sig is not None and self.target_signature is not None:
                        sim = self.reid.compare(self.target_signature, subj_sig)
                        if sim > best_similarity:
                            best_similarity = sim
                            best_subject = subj

                # 2. Fallback to spatial proximity if appearance is close or single candidate
                if best_subject is None or best_similarity < self.reid.similarity_threshold:
                    f_frame_w = f_frame.shape[1]
                    f_frame_h = f_frame.shape[0]
                    min_dist = float("inf")
                    for subj in f_res.all_subjects:
                        sx, sy = subj.target
                        snorm_x = sx / max(1, f_frame_w)
                        snorm_y = sy / max(1, f_frame_h)
                        dist = math.hypot(snorm_x - m_res.norm_x, snorm_y - m_res.norm_y)
                        if dist < min_dist:
                            min_dist = dist
                            best_subject = subj

                if best_subject is not None:
                    f_res.subject_id = best_subject.id
                    f_res.x, f_res.y = best_subject.target
                    f_res.bbox = best_subject.bbox
                    f_res.confidence = best_subject.confidence
                    f_res.is_locked = True
                    match_percent = int(best_similarity * 100) if best_similarity > 0 else 90
                    f_res.gesture_status = f"SYNCED TO MASTER (RE-ID {match_percent}%)"

        # CASE 2: Master LOST the subject (Subject moved out of Master's FoV)
        # Check if Follower can see the subject and execute AUTOMATIC MASTER HANDOFF!
        elif (m_res is None or not m_res.found) and follower_state.is_engaged:
            if (
                self.target_signature is not None
                and current_time < self.target_signature_expiry
                and f_res is not None
                and f_res.all_subjects
                and f_frame is not None
            ):
                best_candidate: Optional[SubjectTrack] = None
                best_sim = 0.0

                for subj in f_res.all_subjects:
                    subj_sig = self.reid.extract_signature(f_frame, subj.bbox)
                    if subj_sig is not None:
                        sim = self.reid.compare(self.target_signature, subj_sig)
                        if sim > best_sim:
                            best_sim = sim
                            best_candidate = subj

                # Verify visual appearance match exceeds threshold
                if best_candidate is not None and best_sim >= self.reid.similarity_threshold:
                    # Check handoff cooldown to avoid thrashing at boundary
                    if (current_time - self.last_handoff_time) > self.handoff_cooldown_sec:
                        # --- EXECUTE AUTOMATIC MASTER HANDOFF ---
                        follower_state.is_master = True
                        master_state.is_master = False
                        self.last_handoff_time = current_time

                        f_res.subject_id = best_candidate.id
                        f_res.x, f_res.y = best_candidate.target
                        f_res.bbox = best_candidate.bbox
                        f_res.confidence = best_candidate.confidence
                        f_res.is_locked = True
                        f_res.gesture_status = f"PROMOTED TO MASTER (RE-ID {int(best_sim * 100)}%)"

                        self.notify(
                            f"⚡ AUTO-HANDOFF: {follower_state.name.upper()} IS NOW MASTER ({int(best_sim * 100)}% Match)",
                            color=(0, 215, 255),
                            duration_sec=3.0,
                        )

    def process_frames(
        self,
        frame_dict: Dict[str, np.ndarray],
        tracker_dict: Dict[str, FaceTracker],
        timestamp: Optional[float] = None,
    ) -> Dict[str, Tuple[np.ndarray, FaceTrackResult]]:
        """
        Process incoming frame(s), run gesture recognition, apply master synchronization & handoff,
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
            track_result = tracker.track(frame, timestamp=now)
            cam_state.last_result = track_result

        # 2. Extract hands from active/engaged camera to evaluate control gestures
        gesture_cam_key = (
            "primary"
            if self.num_cameras == 1
            else ("left" if self.cameras["left"].is_engaged else "right")
        )
        eval_cam = self.cameras.get(gesture_cam_key) or list(self.cameras.values())[0]

        if eval_cam.last_result is not None:
            res = eval_cam.last_result
            r_hand_pt, l_hand_pt = None, None

            if res.hands:
                fcx = (
                    res.bbox[0] + res.bbox[2] // 2
                    if res.bbox
                    else (eval_cam.last_frame.shape[1] // 2 if eval_cam.last_frame is not None else 320)
                )
                for h in res.hands:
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

        # 3. Master / Follower Target Synchronization & Automatic Handoff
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
                self.synchronize_and_handoff(
                    master_state=self.cameras[master_key],
                    follower_state=self.cameras[follower_key],
                    current_time=now,
                )

        # 4. Render Annotations & Overlays for each camera
        for role_key, cam_state in self.cameras.items():
            frame = cam_state.last_frame
            tracker = tracker_dict[role_key]
            res = cam_state.last_result

            if frame is None or res is None:
                continue

            if not cam_state.is_engaged:
                annotated = self._render_disengaged_overlay(frame, cam_state)
            else:
                annotated = tracker.draw_pointer(frame, res)
                self._draw_camera_role_badge(annotated, cam_state)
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

        h = max(img_l.shape[0], img_r.shape[0])
        w_l = int(img_l.shape[1] * (h / img_l.shape[0]))
        w_r = int(img_r.shape[1] * (h / img_r.shape[0]))

        res_l = cv2.resize(img_l, (w_l, h))
        res_r = cv2.resize(img_r, (w_r, h))

        divider = np.zeros((h, 4, 3), dtype=np.uint8)
        divider[:, :] = (0, 215, 255)

        composite = np.hstack([res_l, divider, res_r])
        self._render_global_notification(composite)
        return composite

    def _render_global_notification(self, img: np.ndarray):
        """Render animated notification banner for gesture and handoff events."""
        now = time.time()
        if self.notification_text and now < self.notification_expiry:
            h, w, _ = img.shape
            banner_w = min(w - 40, 680)
            banner_h = 42
            bx = (w - banner_w) // 2
            by = h - 60

            cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), (15, 15, 15), -1)
            cv2.rectangle(img, (bx, by), (bx + banner_w, by + banner_h), self.notification_color, 2)
            cv2.putText(
                img,
                self.notification_text,
                (bx + 15, by + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                self.notification_color,
                2,
                cv2.LINE_AA,
            )
