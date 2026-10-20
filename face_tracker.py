"""
Face Tracker module using MediaPipe Tasks Vision FaceDetector and HandLandmarker.
Features:
- Multi-subject tracking with persistent subject IDs (#1, #2, ...).
- Advanced 1€ Filter and Bounding-Box stabilization.
- Gesture-based Subject Locking:
    * Raise TWO hands up -> Locks onto the subject.
    * Cover face with ONE hand -> Unlocks the subject.
- Visual Reticle, Directional Pointer, Hand Skeleton, and HUD Dashboard.
"""

from __future__ import annotations
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceDetector,
    FaceDetectorOptions,
    RunningMode,
)

from stabilizer import FaceTrackStabilizer
from gesture_lock import HandDetector, GestureLockManager, HandInfo

DEFAULT_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_FACE_MODEL_PATH = Path(__file__).parent / "models" / "blaze_face_short_range.tflite"

KEYPOINT_NAMES = [
    "right_eye",
    "left_eye",
    "nose_tip",
    "mouth_center",
    "right_ear",
    "left_ear",
]

STABILIZER_PRESETS = {
    "smooth": (0.6, 0.03, 1.2),
    "cinematic": (0.2, 0.01, 2.0),
    "responsive": (1.5, 0.08, 0.5),
    "off": (0.0, 0.0, 0.0),
}


def ensure_face_model_exists(
    model_path: str | Path = DEFAULT_FACE_MODEL_PATH,
    url: str = DEFAULT_FACE_MODEL_URL,
) -> Path:
    path = Path(model_path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe face detection model to {path}...")
        urllib.request.urlretrieve(url, path)
        print("Face model download complete.")
    return path


# Backward compatibility alias
ensure_model_exists = ensure_face_model_exists


@dataclass
class SubjectTrack:
    """State for an individually tracked subject across frames."""
    id: int
    bbox: Tuple[int, int, int, int]
    target: Tuple[int, int]
    confidence: float
    keypoints: Dict[str, Tuple[int, int]]
    stabilizer: FaceTrackStabilizer
    lost_frames: int = 0
    is_locked: bool = False
    is_coasting: bool = False


@dataclass
class FaceTrackResult:
    """Encapsulates tracking and gesture-locking results for a frame."""
    found: bool = False
    x: int = 0
    y: int = 0
    norm_x: float = 0.0
    norm_y: float = 0.0
    raw_x: int = 0
    raw_y: int = 0
    bbox: Optional[Tuple[int, int, int, int]] = None
    confidence: float = 0.0
    target_type: str = "center"
    is_coasting: bool = False
    subject_id: Optional[int] = None
    is_locked: bool = False
    lock_progress: float = 0.0
    unlock_progress: float = 0.0
    gesture_status: str = ""
    keypoints: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    all_subjects: List[SubjectTrack] = field(default_factory=list)
    hands: List[HandInfo] = field(default_factory=list)


class MultiSubjectManager:
    """Maintains consistent subject IDs and spatial tracking across frames."""

    def __init__(
        self,
        min_cutoff: float,
        beta: float,
        deadband: float,
        max_lost_frames: int = 5,
        max_locked_lost_frames: int = 25,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
        self.max_lost_frames = max_lost_frames
        self.max_locked_lost_frames = max_locked_lost_frames
        self.next_subject_id = 1
        self.tracks: Dict[int, SubjectTrack] = {}

    def update(
        self,
        raw_detections: List[Dict[str, Any]],
        target_mode: str,
        locked_id: Optional[int],
        timestamp: float,
    ) -> List[SubjectTrack]:
        """Match new raw detections to existing tracks."""
        matched_track_ids = set()
        matched_det_indices = set()

        # Distance-based greedy assignment
        if self.tracks and raw_detections:
            candidates = []
            for det_idx, det in enumerate(raw_detections):
                dbx, dby, dbw, dbh = det["bbox"]
                dcx = dbx + dbw // 2
                dcy = dby + dbh // 2
                for tid, track in self.tracks.items():
                    tbx, tby, tbw, tbh = track.bbox
                    tcx = tbx + tbw // 2
                    tcy = tby + tbh // 2
                    dist = math.hypot(dcx - tcx, dcy - tcy)
                    max_allowed = max(tbw, tbh) * 1.8
                    if dist < max_allowed:
                        candidates.append((dist, det_idx, tid))

            candidates.sort(key=lambda c: c[0])
            for dist, det_idx, tid in candidates:
                if det_idx not in matched_det_indices and tid not in matched_track_ids:
                    matched_det_indices.add(det_idx)
                    matched_track_ids.add(tid)
                    det = raw_detections[det_idx]
                    track = self.tracks[tid]
                    track.lost_frames = 0
                    track.is_locked = (tid == locked_id)

                    # Calculate raw target point
                    raw_target = self._calc_target(det["bbox"], det["keypoints"], target_mode)

                    # Stabilize
                    is_tr, sx, sy, sbbox, conf, skps = track.stabilizer.stabilize(
                        found=True,
                        raw_x=raw_target[0],
                        raw_y=raw_target[1],
                        raw_bbox=det["bbox"],
                        raw_confidence=det["confidence"],
                        raw_keypoints=det["keypoints"],
                        timestamp=timestamp,
                    )
                    track.bbox = sbbox or det["bbox"]
                    track.target = (sx, sy)
                    track.confidence = conf
                    track.keypoints = skps
                    track.is_coasting = False

        # Create new tracks for unmatched detections
        for det_idx, det in enumerate(raw_detections):
            if det_idx not in matched_det_indices:
                sid = self.next_subject_id
                self.next_subject_id += 1

                stabilizer = FaceTrackStabilizer(
                    min_cutoff=self.min_cutoff,
                    beta=self.beta,
                    deadband=self.deadband,
                    max_lost_frames=self.max_lost_frames,
                )
                raw_target = self._calc_target(det["bbox"], det["keypoints"], target_mode)
                is_tr, sx, sy, sbbox, conf, skps = stabilizer.stabilize(
                    found=True,
                    raw_x=raw_target[0],
                    raw_y=raw_target[1],
                    raw_bbox=det["bbox"],
                    raw_confidence=det["confidence"],
                    raw_keypoints=det["keypoints"],
                    timestamp=timestamp,
                )
                self.tracks[sid] = SubjectTrack(
                    id=sid,
                    bbox=sbbox or det["bbox"],
                    target=(sx, sy),
                    confidence=conf,
                    keypoints=skps,
                    stabilizer=stabilizer,
                    lost_frames=0,
                    is_locked=(sid == locked_id),
                    is_coasting=False,
                )

        # Handle unmatched tracks (coasting / track loss)
        dead_tracks = []
        for tid, track in self.tracks.items():
            if tid not in matched_track_ids and tid in self.tracks:
                track.lost_frames += 1
                is_tr, sx, sy, sbbox, conf, skps = track.stabilizer.stabilize(
                    found=False,
                    raw_x=track.target[0],
                    raw_y=track.target[1],
                    raw_bbox=None,
                    raw_confidence=0.0,
                    raw_keypoints={},
                    timestamp=timestamp,
                )
                if is_tr:
                    track.target = (sx, sy)
                    track.confidence = conf
                    track.is_coasting = True
                else:
                    max_allowed_loss = (
                        self.max_locked_lost_frames if tid == locked_id else self.max_lost_frames
                    )
                    if track.lost_frames > max_allowed_loss:
                        dead_tracks.append(tid)

        for tid in dead_tracks:
            del self.tracks[tid]

        return list(self.tracks.values())

    def _calc_target(
        self,
        bbox: Tuple[int, int, int, int],
        kps: Dict[str, Tuple[int, int]],
        mode: str,
    ) -> Tuple[int, int]:
        bx, by, bw, bh = bbox
        if mode == "nose" and "nose_tip" in kps:
            return kps["nose_tip"]
        elif mode == "eyes_center" and "right_eye" in kps and "left_eye" in kps:
            rx, ry = kps["right_eye"]
            lx, ly = kps["left_eye"]
            return ((rx + lx) // 2, (ry + ly) // 2)
        return (bx + bw // 2, by + bh // 2)


class FaceTracker:
    """
    Real-time face tracking and (x, y) target pointer with gesture locking.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_FACE_MODEL_PATH,
        min_detection_confidence: float = 0.5,
        min_suppression_threshold: float = 0.3,
        target_mode: str = "center",
        smoothing: float = 0.6,
        stabilize: bool = True,
        stabilizer_preset: str = "smooth",
        min_cutoff: Optional[float] = None,
        beta: Optional[float] = None,
        deadband: Optional[float] = None,
        max_lost_frames: int = 5,
        enable_gesture_lock: bool = True,
        delegate: str = "auto",
    ):
        self.model_path = ensure_face_model_exists(model_path)
        self.target_mode = target_mode
        self.stabilize_enabled = stabilize and stabilizer_preset != "off"
        self.stabilizer_preset = stabilizer_preset
        self.enable_gesture_lock = enable_gesture_lock
        self.delegate_request = delegate.lower()

        # Resolve 1€ filter parameters
        preset_vals = STABILIZER_PRESETS.get(stabilizer_preset, STABILIZER_PRESETS["smooth"])
        self.c_min = min_cutoff if min_cutoff is not None else preset_vals[0]
        self.b_val = beta if beta is not None else preset_vals[1]
        self.db_val = deadband if deadband is not None else preset_vals[2]

        self.multi_manager = MultiSubjectManager(
            min_cutoff=self.c_min,
            beta=self.b_val,
            deadband=self.db_val,
            max_lost_frames=max_lost_frames,
        )

        # Initialize Face Detector:
        # Note: In MediaPipe Tasks 1.x on Linux, FaceDetector defaults to experimental LiteRT WebGPU
        # which fails on tensor buffer allocation. FaceDetector runs on CPU at ~4.7ms (210+ FPS) via SIMD.
        # GPU acceleration is dedicated to the heavy HandLandmarker model (~9.3ms via EGL/OpenGL ES 3.2).
        options = FaceDetectorOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=min_suppression_threshold,
        )
        self.detector = FaceDetector.create_from_options(options)
        self.face_delegate = "cpu"

        # Hand Detector & Gesture Lock Manager (uses GPU via EGL/OpenGL ES 3.2 on Intel Arc)
        self.hand_detector: Optional[HandDetector] = None
        self.gesture_manager = GestureLockManager()
        if self.enable_gesture_lock:
            self.hand_detector = HandDetector(max_num_hands=6, delegate=self.delegate_request)

    def close(self):
        if hasattr(self, "detector") and self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None
        if self.hand_detector is not None:
            try:
                self.hand_detector.close()
            except Exception:
                pass
            self.hand_detector = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def reset_smoothing(self):
        self.multi_manager.tracks.clear()
        self.gesture_manager.unlock()

    def unlock_subject(self):
        """Force unlock any locked subject."""
        self.gesture_manager.unlock()

    def lock_subject(self, subject_id: int):
        """Force lock onto a specific subject ID."""
        self.gesture_manager.lock_subject(subject_id)

    def track(self, frame: np.ndarray, timestamp: Optional[float] = None) -> FaceTrackResult:
        """Process a frame, detect faces & hands, handle gestures, and return tracking result."""
        now = timestamp if timestamp is not None else time.time()
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # 1. Detect faces
        detection_result = self.detector.detect(mp_image)
        raw_detections: List[Dict[str, Any]] = []

        if detection_result.detections:
            for det in detection_result.detections:
                bbox_proto = det.bounding_box
                score = float(det.categories[0].score) if det.categories else 1.0

                bx = max(0, int(bbox_proto.origin_x))
                by = max(0, int(bbox_proto.origin_y))
                bw = min(w - bx, int(bbox_proto.width))
                bh = min(h - by, int(bbox_proto.height))

                kp_dict: Dict[str, Tuple[int, int]] = {}
                for idx, kp in enumerate(det.keypoints):
                    if idx < len(KEYPOINT_NAMES):
                        kpx = int(np.clip(kp.x * w, 0, w - 1))
                        kpy = int(np.clip(kp.y * h, 0, h - 1))
                        kp_dict[KEYPOINT_NAMES[idx]] = (kpx, kpy)

                raw_detections.append({
                    "bbox": (bx, by, bw, bh),
                    "confidence": score,
                    "keypoints": kp_dict,
                    "area": bw * bh,
                })

        # 2. Detect hands (if gesture lock enabled)
        hands: List[HandInfo] = []
        if self.enable_gesture_lock and self.hand_detector is not None:
            hands = self.hand_detector.detect(frame)

        # 3. Update Multi-Subject Tracking
        locked_id = self.gesture_manager.locked_subject_id
        active_subjects = self.multi_manager.update(
            raw_detections, self.target_mode, locked_id, now
        )

        # 4. Update Gesture Lock State Machine
        gesture_status = "GESTURE LOCK DISABLED"
        if self.enable_gesture_lock:
            subject_tuples = [(s.id, s.bbox) for s in active_subjects]
            locked_id, gesture_status = self.gesture_manager.update(subject_tuples, hands)

        if not active_subjects:
            return FaceTrackResult(
                found=False,
                target_type=self.target_mode,
                gesture_status=gesture_status,
                hands=hands,
            )

        # 5. Determine Primary Subject to Point At
        # Priority: Locked Subject > Largest/Closest Subject
        primary: Optional[SubjectTrack] = None
        if locked_id is not None:
            for s in active_subjects:
                if s.id == locked_id:
                    primary = s
                    break

        if primary is None:
            # Default to largest face area
            primary = max(active_subjects, key=lambda s: s.bbox[2] * s.bbox[3])

        tx, ty = primary.target
        norm_x = float(np.clip(tx / max(w, 1), 0.0, 1.0))
        norm_y = float(np.clip(ty / max(h, 1), 0.0, 1.0))

        return FaceTrackResult(
            found=True,
            x=tx,
            y=ty,
            norm_x=norm_x,
            norm_y=norm_y,
            raw_x=tx,
            raw_y=ty,
            bbox=primary.bbox,
            confidence=primary.confidence,
            target_type=self.target_mode,
            is_coasting=primary.is_coasting,
            subject_id=primary.id,
            is_locked=(primary.id == locked_id),
            lock_progress=self.gesture_manager.lock_progress,
            unlock_progress=self.gesture_manager.unlock_progress,
            gesture_status=gesture_status,
            keypoints=primary.keypoints,
            all_subjects=active_subjects,
            hands=hands,
        )

    def draw_pointer(
        self,
        frame: np.ndarray,
        result: FaceTrackResult,
        show_hud: bool = True,
        show_bbox: bool = True,
        show_arrow: bool = True,
        show_hands: bool = True,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Draw visual pointer, multi-subject boxes, lock status, and HUD."""
        annotated = frame.copy()
        h, w, _ = annotated.shape

        # 1. Draw detected hands skeleton/dots
        if show_hands and result.hands:
            for hand in result.hands:
                hx, hy, hw, hh = hand.bbox
                cv2.circle(annotated, hand.center, 6, (0, 255, 200), -1, cv2.LINE_AA)
                cv2.circle(annotated, hand.wrist, 4, (255, 100, 0), -1, cv2.LINE_AA)
                # Draw thumb and finger tips
                for tip_idx in [4, 8, 12, 16, 20]:
                    if tip_idx < len(hand.landmarks):
                        cv2.circle(annotated, hand.landmarks[tip_idx], 3, (0, 255, 100), -1, cv2.LINE_AA)

        if not result.found:
            if show_hud:
                self._draw_status_badge(
                    annotated,
                    text="STATUS: SEARCHING FOR SUBJECTS",
                    color=(0, 140, 255),
                    pos=(20, 35),
                )
            return annotated

        # 2. Draw all active subjects
        if show_bbox:
            for s in result.all_subjects:
                is_primary = (s.id == result.subject_id)
                bx, by, bw, bh = s.bbox

                if s.id == result.subject_id and result.is_locked:
                    color = (0, 215, 255)  # Bright Gold for Locked
                    label = f"LOCKED #{s.id}"
                elif is_primary:
                    color = (0, 255, 127)  # Vibrant Green for Selected
                    label = f"SUBJECT #{s.id}"
                else:
                    color = (130, 130, 130)  # Muted Gray for other subjects
                    label = f"#{s.id}"

                self._draw_sleek_bbox(annotated, bx, by, bw, bh, color=color, is_primary=is_primary)

                # Subject badge above bbox
                cv2.putText(
                    annotated,
                    label,
                    (bx, max(18, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    color,
                    1,
                    cv2.LINE_AA,
                )

                # Keypoint dots for primary subject
                if is_primary:
                    for kp in s.keypoints.values():
                        cv2.circle(annotated, kp, 3, (255, 200, 0), -1, cv2.LINE_AA)

        # 3. Draw Target Reticle & Pointer Arrow at (x, y)
        tx, ty = result.x, result.y
        reticle_color = (0, 215, 255) if result.is_locked else (0, 255, 255)
        self._draw_reticle(annotated, tx, ty, color=reticle_color)

        if show_arrow:
            self._draw_pointer_arrow(annotated, tx, ty, color=reticle_color)

        # 4. Target coordinate label
        lock_icon = "[LOCKED] " if result.is_locked else ""
        label = f"{lock_icon}({tx}, {ty})"
        label_pos = (tx + 22, ty - 12)
        lx = min(w - 140, max(10, label_pos[0]))
        ly = max(25, min(h - 15, label_pos[1]))
        cv2.putText(annotated, label, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.52, reticle_color, 1, cv2.LINE_AA)

        # 5. Draw Lock / Unlock Progress indicators
        if result.lock_progress > 0.0 and not result.is_locked:
            self._draw_progress_meter(
                annotated,
                pos=(tx, max(40, ty - 50)),
                progress=result.lock_progress,
                text="LOCKING (2 HANDS UP)",
                color=(0, 215, 255),
            )
        elif result.unlock_progress > 0.0 and result.is_locked:
            self._draw_progress_meter(
                annotated,
                pos=(tx, max(40, ty - 50)),
                progress=result.unlock_progress,
                text="UNLOCKING (FACE COVERED)",
                color=(0, 100, 255),
            )

        # 6. HUD Dashboard
        if show_hud:
            self._draw_hud_panel(annotated, result, fps=fps)

        return annotated

    def _draw_reticle(
        self,
        img: np.ndarray,
        x: int,
        y: int,
        radius: int = 18,
        gap: int = 6,
        arm: int = 14,
        color: Tuple[int, int, int] = (0, 255, 255),
    ):
        cv2.circle(img, (x, y), radius, color, 1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.line(img, (x - radius - arm, y), (x - gap, y), color, 2, cv2.LINE_AA)
        cv2.line(img, (x + gap, y), (x + radius + arm, y), color, 2, cv2.LINE_AA)
        cv2.line(img, (x, y - radius - arm), (x, y - gap), color, 2, cv2.LINE_AA)
        cv2.line(img, (x, y + gap), (x, y + radius + arm), color, 2, cv2.LINE_AA)

    def _draw_pointer_arrow(
        self,
        img: np.ndarray,
        x: int,
        y: int,
        color: Tuple[int, int, int] = (0, 220, 255),
    ):
        offset_len = 36
        start_pt = (max(0, x - offset_len), max(0, y - offset_len))
        end_pt = (x - 8, y - 8)
        cv2.arrowedLine(img, start_pt, end_pt, color, 2, cv2.LINE_AA, tipLength=0.35)

    def _draw_sleek_bbox(
        self,
        img: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        color: Tuple[int, int, int],
        is_primary: bool = True,
        corner_len: int = 16,
    ):
        thickness = 1 if not is_primary else 2
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)

        if is_primary:
            c_len = min(corner_len, w // 3, h // 3)
            c_thick = 3
            # Corners
            cv2.line(img, (x, y), (x + c_len, y), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x, y), (x, y + c_len), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x + w, y), (x + w - c_len, y), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x + w, y), (x + w, y + c_len), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x, y + h), (x + c_len, y + h), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x, y + h), (x, y + h - c_len), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x + w, y + h), (x + w - c_len, y + h), color, c_thick, cv2.LINE_AA)
            cv2.line(img, (x + w, y + h), (x + w, y + h - c_len), color, c_thick, cv2.LINE_AA)

    def _draw_progress_meter(
        self,
        img: np.ndarray,
        pos: Tuple[int, int],
        progress: float,
        text: str,
        color: Tuple[int, int, int],
    ):
        x, y = pos
        bar_w, bar_h = 160, 12
        bx0 = max(10, x - bar_w // 2)
        by0 = max(20, y)

        cv2.rectangle(img, (bx0 - 2, by0 - 18), (bx0 + bar_w + 2, by0 + bar_h + 2), (15, 15, 15), -1)
        cv2.rectangle(img, (bx0, by0), (bx0 + bar_w, by0 + bar_h), (80, 80, 80), 1)

        fill_w = int(bar_w * np.clip(progress, 0.0, 1.0))
        if fill_w > 0:
            cv2.rectangle(img, (bx0 + 1, by0 + 1), (bx0 + fill_w - 1, by0 + bar_h - 1), color, -1)

        cv2.putText(
            img,
            f"{text} {int(progress * 100)}%",
            (bx0, by0 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

    def _draw_status_badge(
        self,
        img: np.ndarray,
        text: str,
        color: Tuple[int, int, int],
        pos: Tuple[int, int],
    ):
        x, y = pos
        cv2.rectangle(img, (x - 6, y - 20), (x + 320, y + 8), (20, 20, 20), -1)
        cv2.rectangle(img, (x - 6, y - 20), (x + 320, y + 8), color, 1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    def _draw_hud_panel(
        self,
        img: np.ndarray,
        result: FaceTrackResult,
        fps: Optional[float] = None,
    ):
        x0, y0 = 15, 15
        panel_w, panel_h = 320, 150
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        border_color = (0, 215, 255) if result.is_locked else (0, 255, 255)
        cv2.rectangle(img, (x0, y0), (x0 + panel_w, y0 + panel_h), border_color, 1)

        lock_badge = f"LOCKED ON #{result.subject_id} [STABILIZED]" if result.is_locked else f"TRACKING #{result.subject_id} [UNLOCKED]"
        status_color = (0, 215, 255) if result.is_locked else (0, 255, 127)

        lines = [
            (lock_badge, status_color),
            (f"Target (X, Y):   ({result.x}, {result.y}) px", (0, 255, 255)),
            (f"Normalized:      ({result.norm_x:.3f}, {result.norm_y:.3f})", (220, 220, 220)),
            (f"Confidence:      {result.confidence * 100:.1f}%", (200, 200, 200)),
            (f"Subjects Seen:   {len(result.all_subjects)} active | Hands: {len(result.hands)}", (180, 230, 255)),
            (f"Gesture:         {result.gesture_status}", (255, 180, 50) if result.is_locked else (180, 180, 180)),
        ]
        if fps is not None:
            lines.append((f"FPS:             {fps:.1f}", (180, 180, 255)))

        for i, (line_text, color) in enumerate(lines):
            line_y = y0 + 18 + (i * 18)
            font_scale = 0.42 if i > 0 else 0.46
            thickness = 2 if i == 0 else 1
            cv2.putText(
                img,
                line_text,
                (x0 + 10, line_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
