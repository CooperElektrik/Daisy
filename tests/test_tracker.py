"""
Unit and integration tests for Daisy FaceTracker.
"""

import numpy as np

from daisy import (
    FaceTracker,
    ensure_face_model_exists,
)


def test_ensure_model_exists():
    path = ensure_face_model_exists()
    assert path.is_file()
    assert path.stat().st_size > 50_000


def test_tracker_context_manager():
    with FaceTracker(delegate="cpu") as tracker:
        assert tracker.detector is not None
        assert tracker.actual_delegate == "cpu"
    assert tracker.detector is None


def test_tracker_delegate_fallback(sample_image, monkeypatch):
    with FaceTracker(delegate="auto") as tracker:
        assert tracker.actual_delegate == "cpu"
        result = tracker.track(sample_image)
        assert result.found is True

    original_build = FaceTracker._build_detector

    def mock_build(self, delegate, min_det, min_sup):
        if delegate.name == "GPU":
            raise RuntimeError("Simulated GPU delegate failure")
        return original_build(self, delegate, min_det, min_sup)

    monkeypatch.setattr(FaceTracker, "_build_detector", mock_build)
    with FaceTracker(delegate="gpu") as gpu_tracker:
        assert gpu_tracker.actual_delegate == "cpu"
        result = gpu_tracker.track(sample_image)
        assert result.found is True


def test_face_detection_center(sample_image):
    with FaceTracker(delegate="cpu") as tracker:
        result = tracker.track(sample_image)

        assert result.found is True
        h, w, _ = sample_image.shape

        assert 0 <= result.x < w
        assert 0 <= result.y < h
        assert 0.0 <= result.norm_x <= 1.0
        assert 0.0 <= result.norm_y <= 1.0

        assert result.bbox is not None
        bx, by, bw, bh = result.bbox
        assert bw > 50 and bh > 50
        assert bx + bw <= w
        assert by + bh <= h

        expected_cx = bx + bw // 2
        expected_cy = by + bh // 2
        assert abs(result.x - expected_cx) <= 1
        assert abs(result.y - expected_cy) <= 1

        assert result.subject_id is not None
        assert len(result.all_subjects) >= 1


def test_multi_frame_tracking_and_reset(sample_image):
    with FaceTracker(delegate="cpu") as tracker:
        res1 = tracker.track(sample_image, timestamp=0.0)
        res2 = tracker.track(sample_image, timestamp=0.033)
        assert res1.found is True
        assert res2.found is True
        assert res2.subject_id == res1.subject_id

        tracker.reset_smoothing()
        assert tracker.multi_manager.tracks == {}


def test_no_face_blank_image(blank_image):
    with FaceTracker(delegate="cpu") as tracker:
        result = tracker.track(blank_image)
        assert result.found is False
        assert result.bbox is None

        annotated = tracker.draw_pointer(blank_image, result)
        assert np.array_equal(annotated, blank_image)


def test_draw_pointer_minimal_overlay(sample_image):
    with FaceTracker(delegate="cpu") as tracker:
        result = tracker.track(sample_image)
        annotated = tracker.draw_pointer(
            sample_image,
            result,
            show_bbox=True,
            show_target=True,
        )

        assert annotated.shape == sample_image.shape
        assert not np.array_equal(annotated, sample_image)
