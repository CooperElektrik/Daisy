"""
Core Face Tracker module using MediaPipe Tasks Vision FaceDetector.
Features:
- Multi-subject tracking with persistent subject IDs (#1, #2, ...).
- Fast, low-lag 1€ Filter stabilization and lost-frame coasting.
- Face center (x, y) coordinate output and minimal bbox + target point rendering.
"""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceDetector,
    FaceDetectorOptions,
    RunningMode,
)

from .stabilizer import FaceTrackStabilizer

DEFAULT_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


def ensure_face_model_exists(
    model_path: Optional[str | Path] = None,
    url: str = DEFAULT_FACE_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe face detector model file exists locally."""
    if model_path is not None:
        path = Path(model_path)
    else:
        cwd_model = Path.cwd() / "models" / "blaze_face_short_range.tflite"
        if cwd_model.is_file():
            return cwd_model
        path = Path.home() / ".cache" / "mediapipe-models" / "blaze_face_short_range.tflite"

    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe face detection model to {path}...")
        urllib.request.urlretrieve(url, path)
        print("Face model download complete.")
    return path


@dataclass
class SubjectTrack:
    """State for an individually tracked subject across frames."""

    id: int
    bbox: Tuple[int, int, int, int]
    target: Tuple[int, int]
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
    bbox: Optional[Tuple[int, int, int, int]] = None
    confidence: float = 0.0
    is_coasting: bool = False
    subject_id: Optional[int] = None
    all_subjects: List[SubjectTrack] = field(default_factory=list)


class MultiSubjectManager:
    """Maintains consistent subject IDs and stabilized center targets across frames."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.06,
        deadband: float = 0.8,
        max_lost_frames: int = 5,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.deadband = deadband
        self.max_lost_frames = max_lost_frames
        self.next_subject_id = 1
        self.tracks: Dict[int, SubjectTrack] = {}

    @staticmethod
    def _bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        bx, by, bw, bh = bbox
        return (bx + bw // 2, by + bh // 2)

    def update(
        self,
        raw_detections: List[Dict[str, Any]],
        timestamp: float,
    ) -> List[SubjectTrack]:
        """Match new raw detections to existing tracks and coast/prune lost tracks."""
        matched_track_ids = set()
        matched_det_indices = set()

        if self.tracks and raw_detections:
            candidates = []
            for det_idx, det in enumerate(raw_detections):
                dcx, dcy = self._bbox_center(det["bbox"])
                for tid, track in self.tracks.items():
                    tbx, tby, tbw, tbh = track.bbox
                    tcx, tcy = tbx + tbw // 2, tby + tbh // 2
                    dist = math.hypot(dcx - tcx, dcy - tcy)
                    if dist < max(tbw, tbh) * 1.8:
                        candidates.append((dist, det_idx, tid))

            candidates.sort(key=lambda c: c[0])
            for _, det_idx, tid in candidates:
                if det_idx in matched_det_indices or tid in matched_track_ids:
                    continue
                matched_det_indices.add(det_idx)
                matched_track_ids.add(tid)

                det = raw_detections[det_idx]
                track = self.tracks[tid]
                track.lost_frames = 0
                raw_cx, raw_cy = self._bbox_center(det["bbox"])

                _, sx, sy, sbbox, conf = track.stabilizer.stabilize(
                    found=True,
                    raw_x=raw_cx,
                    raw_y=raw_cy,
                    raw_bbox=det["bbox"],
                    raw_confidence=det["confidence"],
                    timestamp=timestamp,
                )
                track.bbox = sbbox or det["bbox"]
                track.target = (sx, sy)
                track.confidence = conf
                track.is_coasting = False

        for det_idx, det in enumerate(raw_detections):
            if det_idx in matched_det_indices:
                continue
            sid = self.next_subject_id
            self.next_subject_id += 1

            stabilizer = FaceTrackStabilizer(
                min_cutoff=self.min_cutoff,
                beta=self.beta,
                deadband=self.deadband,
                max_lost_frames=self.max_lost_frames,
            )
            raw_cx, raw_cy = self._bbox_center(det["bbox"])
            _, sx, sy, sbbox, conf = stabilizer.stabilize(
                found=True,
                raw_x=raw_cx,
                raw_y=raw_cy,
                raw_bbox=det["bbox"],
                raw_confidence=det["confidence"],
                timestamp=timestamp,
            )
            self.tracks[sid] = SubjectTrack(
                id=sid,
                bbox=sbbox or det["bbox"],
                target=(sx, sy),
                confidence=conf,
                stabilizer=stabilizer,
            )

        dead_tracks = []
        for tid, track in self.tracks.items():
            if tid in matched_track_ids:
                continue
            track.lost_frames += 1
            is_tracked, sx, sy, _, conf = track.stabilizer.stabilize(
                found=False,
                raw_x=track.target[0],
                raw_y=track.target[1],
                raw_bbox=None,
                raw_confidence=0.0,
                timestamp=timestamp,
            )
            if is_tracked:
                track.target = (sx, sy)
                track.confidence = conf
                track.is_coasting = True
            else:
                dead_tracks.append(tid)

        for tid in dead_tracks:
            del self.tracks[tid]

        return list(self.tracks.values())


class FaceTracker:
    """Real-time face tracker outputting stabilized face center (x, y) coordinates."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        min_detection_confidence: float = 0.5,
        min_suppression_threshold: float = 0.3,
        max_lost_frames: int = 5,
        delegate: str = "auto",
    ):
        self.model_path = ensure_face_model_exists(model_path)
        self.delegate_request = delegate.lower()
        self.multi_manager = MultiSubjectManager(max_lost_frames=max_lost_frames)
        self.detector, self.actual_delegate = self._create_detector(
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=min_suppression_threshold,
        )

    def _build_detector(
        self,
        delegate: BaseOptions.Delegate,
        min_detection_confidence: float,
        min_suppression_threshold: float,
    ) -> FaceDetector:
        options = FaceDetectorOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=delegate,
            ),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=min_suppression_threshold,
        )
        return FaceDetector.create_from_options(options)

    def _create_detector(
        self,
        min_detection_confidence: float,
        min_suppression_threshold: float,
        force_cpu: bool = False,
    ) -> Tuple[FaceDetector, str]:
        """Initialize FaceDetector with requested delegate, falling back to CPU on error."""
        self._min_detection_confidence = min_detection_confidence
        self._min_suppression_threshold = min_suppression_threshold

        # 'auto' uses CPU for BlazeFace short-range (fast, avoids WebGPU tensor buffer issues).
        # 'gpu' attempts GPU and falls back to CPU on init or first-inference error.
        if not force_cpu and self.delegate_request == "gpu":
            try:
                return self._build_detector(
                    BaseOptions.Delegate.GPU,
                    min_detection_confidence,
                    min_suppression_threshold,
                ), "gpu"
            except Exception:
                pass

        return self._build_detector(
            BaseOptions.Delegate.CPU,
            min_detection_confidence,
            min_suppression_threshold,
        ), "cpu"

    def close(self) -> None:
        if getattr(self, "detector", None) is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset_smoothing(self) -> None:
        self.multi_manager.tracks.clear()

    def track(self, frame: np.ndarray, timestamp: Optional[float] = None) -> FaceTrackResult:
        now = timestamp if timestamp is not None else time.time()
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        try:
            detection_result = self.detector.detect(mp_image)
        except Exception:
            if self.actual_delegate != "gpu":
                raise
            self.close()
            self.detector, self.actual_delegate = self._create_detector(
                min_detection_confidence=self._min_detection_confidence,
                min_suppression_threshold=self._min_suppression_threshold,
                force_cpu=True,
            )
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
                if bw > 0 and bh > 0:
                    raw_detections.append({
                        "bbox": (bx, by, bw, bh),
                        "confidence": score,
                    })

        active_subjects = self.multi_manager.update(raw_detections, now)
        if not active_subjects:
            return FaceTrackResult(found=False)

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
            bbox=primary.bbox,
            confidence=primary.confidence,
            is_coasting=primary.is_coasting,
            subject_id=primary.id,
            all_subjects=active_subjects,
        )

    def draw_pointer(
        self,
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
            for s in result.all_subjects:
                is_primary = (s.id == result.subject_id)
                bx, by, bw, bh = s.bbox
                color = (0, 255, 127) if is_primary else (130, 130, 130)
                thickness = 2 if is_primary else 1
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, thickness, cv2.LINE_AA)

        if show_target:
            tx, ty = result.x, result.y
            cv2.circle(annotated, (tx, ty), 5, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(annotated, (tx, ty), 9, (0, 255, 255), 1, cv2.LINE_AA)

        return annotated
