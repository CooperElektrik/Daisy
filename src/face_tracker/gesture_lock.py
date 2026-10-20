"""
Gesture Lock module using MediaPipe HandLandmarker.
Implements:
- Two hands up -> Lock onto subject
- Cover face with one hand -> Unlock subject
"""

from __future__ import annotations
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

DEFAULT_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_hand_model_exists(
    model_path: Optional[str | Path] = None,
    url: str = DEFAULT_HAND_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe hand landmarker model file exists."""
    if model_path is not None:
        path = Path(model_path)
    else:
        cwd_model = Path.cwd() / "models" / "hand_landmarker.task"
        if cwd_model.is_file():
            return cwd_model
        path = Path.home() / ".cache" / "mediapipe-models" / "hand_landmarker.task"

    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand landmarker model to {path}...")
        urllib.request.urlretrieve(url, path)
        print("Hand model download complete.")
    return path


@dataclass
class HandInfo:
    """Information for a detected hand."""
    landmarks: List[Tuple[int, int]]  # 21 pixel coordinates
    bbox: Tuple[int, int, int, int]    # (x, y, w, h)
    center: Tuple[int, int]            # (cx, cy)
    wrist: Tuple[int, int]             # landmark 0
    confidence: float
    is_left: bool


class HandDetector:
    """Wrapper around MediaPipe HandLandmarker with Intel Arc GPU acceleration."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        max_num_hands: int = 6,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        delegate: str = "auto",
    ):
        self.model_path = ensure_hand_model_exists(model_path)
        self.delegate_request = delegate.lower()

        delegate_enum = (
            BaseOptions.Delegate.GPU
            if self.delegate_request in ("gpu", "auto")
            else BaseOptions.Delegate.CPU
        )

        try:
            options = HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=delegate_enum,
                ),
                running_mode=RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
            )
            self.landmarker = HandLandmarker.create_from_options(options)
            self.actual_delegate = "gpu" if delegate_enum == BaseOptions.Delegate.GPU else "cpu"
        except Exception:
            options = HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
            )
            self.landmarker = HandLandmarker.create_from_options(options)
            self.actual_delegate = "cpu"

    def close(self):
        if hasattr(self, "landmarker") and self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None

    def detect(self, bgr_frame: np.ndarray) -> List[HandInfo]:
        """Detect hands in a BGR frame and return list of HandInfo."""
        h, w, _ = bgr_frame.shape
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_img)

        hands: List[HandInfo] = []
        if not result.hand_landmarks:
            return hands

        for idx, lms in enumerate(result.hand_landmarks):
            px_lms = []
            xs, ys = [], []
            for lm in lms:
                px = int(np.clip(lm.x * w, 0, w - 1))
                py = int(np.clip(lm.y * h, 0, h - 1))
                px_lms.append((px, py))
                xs.append(px)
                ys.append(py)

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            bw = max(1, max_x - min_x)
            bh = max(1, max_y - min_y)
            cx = (min_x + max_x) // 2
            cy = (min_y + max_y) // 2

            score = 1.0
            is_left = False
            if result.handedness and idx < len(result.handedness):
                categories = result.handedness[idx]
                if categories:
                    score = float(categories[0].score)
                    is_left = categories[0].category_name == "Left"

            hands.append(HandInfo(
                landmarks=px_lms,
                bbox=(min_x, min_y, bw, bh),
                center=(cx, cy),
                wrist=px_lms[0],
                confidence=score,
                is_left=is_left,
            ))

        return hands


class GestureLockManager:
    """
    Manages subject locking and unlocking via hand gestures:
    - Lock: Subject raises TWO hands up (held for lock_threshold frames)
    - Unlock: Locked subject covers face with ONE hand (held for unlock_threshold frames)
    """

    def __init__(
        self,
        lock_required_frames: int = 7,
        unlock_required_frames: int = 6,
    ):
        self.lock_required_frames = lock_required_frames
        self.unlock_required_frames = unlock_required_frames

        self.locked_subject_id: Optional[int] = None
        self.lock_progress: float = 0.0
        self.unlock_progress: float = 0.0
        self.candidate_lock_id: Optional[int] = None
        self._lock_counter = 0
        self._unlock_counter = 0
        self.last_gesture_event: Optional[str] = None
        self._event_timestamp: float = 0.0

    def is_locked(self) -> bool:
        return self.locked_subject_id is not None

    def unlock(self):
        """Force unlock."""
        self.locked_subject_id = None
        self.candidate_lock_id = None
        self.lock_progress = 0.0
        self.unlock_progress = 0.0
        self._lock_counter = 0
        self._unlock_counter = 0
        self.last_gesture_event = "UNLOCKED"
        self._event_timestamp = time.time()

    def lock_subject(self, subject_id: int):
        """Force lock onto a subject."""
        self.locked_subject_id = subject_id
        self.candidate_lock_id = None
        self.lock_progress = 1.0
        self.unlock_progress = 0.0
        self._lock_counter = self.lock_required_frames
        self._unlock_counter = 0
        self.last_gesture_event = f"LOCKED_SUBJECT_{subject_id}"
        self._event_timestamp = time.time()

    def _is_two_hands_up(
        self,
        face_bbox: Tuple[int, int, int, int],
        hands: List[HandInfo],
    ) -> bool:
        fx, fy, fw, fh = face_bbox
        fcx = fx + fw // 2
        chest_level = fy + int(fh * 1.5)

        raised_hands = []
        for h in hands:
            hcx, hcy = h.center
            if abs(hcx - fcx) > fw * 3.0:
                continue
            if hcy > chest_level and h.wrist[1] > chest_level:
                continue
            if self._hand_covers_face(face_bbox, h):
                continue
            raised_hands.append(h)

        if len(raised_hands) < 2:
            return False

        left_side = [h for h in raised_hands if h.center[0] < fcx + fw * 0.2]
        right_side = [h for h in raised_hands if h.center[0] > fcx - fw * 0.2]

        if left_side and right_side and (left_side[0] != right_side[0] or len(raised_hands) >= 2):
            return True

        if len(raised_hands) >= 2:
            dx = abs(raised_hands[0].center[0] - raised_hands[1].center[0])
            if dx > fw * 0.6:
                return True

        return False

    def _hand_covers_face(
        self,
        face_bbox: Tuple[int, int, int, int],
        hand: HandInfo,
    ) -> bool:
        fx, fy, fw, fh = face_bbox
        hx, hy, hw, hh = hand.bbox

        ix1 = max(fx, hx)
        iy1 = max(fy, hy)
        ix2 = min(fx + fw, hx + hw)
        iy2 = min(fy + fh, hy + hh)

        if ix2 > ix1 and iy2 > iy1:
            intersection_area = (ix2 - ix1) * (iy2 - iy1)
            hand_area = max(1, hw * hh)
            face_area = max(1, fw * fh)

            ratio_hand = intersection_area / hand_area
            ratio_face = intersection_area / face_area

            if ratio_hand > 0.35 or ratio_face > 0.25:
                return True

        core_x1, core_x2 = fx + int(fw * 0.1), fx + int(fw * 0.9)
        core_y1, core_y2 = fy + int(fh * 0.1), fy + int(fh * 0.9)

        for idx in [0, 9, 12]:
            if idx < len(hand.landmarks):
                lx, ly = hand.landmarks[idx]
                if core_x1 <= lx <= core_x2 and core_y1 <= ly <= core_y2:
                    return True

        return False

    def _is_face_covered(
        self,
        face_bbox: Tuple[int, int, int, int],
        hands: List[HandInfo],
    ) -> bool:
        for h in hands:
            if self._hand_covers_face(face_bbox, h):
                return True
        return False

    def update(
        self,
        subjects: List[Tuple[int, Tuple[int, int, int, int]]],
        hands: List[HandInfo],
    ) -> Tuple[Optional[int], str]:
        if self.locked_subject_id is not None:
            locked_face = None
            for sid, bbox in subjects:
                if sid == self.locked_subject_id:
                    locked_face = bbox
                    break

            if locked_face is not None:
                if self._is_face_covered(locked_face, hands):
                    self._unlock_counter += 1
                    self.unlock_progress = min(1.0, self._unlock_counter / self.unlock_required_frames)
                    if self._unlock_counter >= self.unlock_required_frames:
                        unlocked_id = self.locked_subject_id
                        self.unlock()
                        return None, f"UNLOCKED (Subject #{unlocked_id})"
                    return self.locked_subject_id, f"UNLOCKING... {int(self.unlock_progress * 100)}%"
                else:
                    self._unlock_counter = max(0, self._unlock_counter - 1)
                    self.unlock_progress = self._unlock_counter / self.unlock_required_frames

            return self.locked_subject_id, f"LOCKED: Subject #{self.locked_subject_id}"

        best_candidate: Optional[int] = None
        for sid, bbox in subjects:
            if self._is_two_hands_up(bbox, hands):
                best_candidate = sid
                break

        if best_candidate is not None:
            if self.candidate_lock_id == best_candidate:
                self._lock_counter += 1
            else:
                self.candidate_lock_id = best_candidate
                self._lock_counter = 1

            self.lock_progress = min(1.0, self._lock_counter / self.lock_required_frames)
            if self._lock_counter >= self.lock_required_frames:
                self.lock_subject(best_candidate)
                return self.locked_subject_id, f"LOCKED ON SUBJECT #{best_candidate}!"

            return None, f"LOCKING SUBJECT #{best_candidate}... {int(self.lock_progress * 100)}%"

        else:
            self._lock_counter = max(0, self._lock_counter - 1)
            self.lock_progress = self._lock_counter / self.lock_required_frames
            if self._lock_counter == 0:
                self.candidate_lock_id = None

            return None, "SEARCHING (Raise 2 hands to lock)"
