"""
Unit and integration tests for FaceTracker and gesture subject locking.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from face_tracker import FaceTracker, FaceTrackResult, ensure_model_exists
from gesture_lock import HandInfo


@pytest.fixture(scope="session")
def sample_image():
    """Load sample image containing a face for testing."""
    img_path = Path(__file__).parent / "sample_face.jpg"
    assert img_path.is_file(), f"Sample image not found at {img_path}"
    img = cv2.imread(str(img_path))
    assert img is not None, "Failed to decode sample image"
    return img


@pytest.fixture(scope="session")
def blank_image():
    """Create a black 640x480 test image with no face."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_ensure_model_exists():
    path = ensure_model_exists()
    assert path.is_file()
    assert path.stat().st_size > 50_000


def test_tracker_context_manager():
    with FaceTracker(enable_gesture_lock=False) as tracker:
        assert tracker.detector is not None
    assert tracker.detector is None


def test_face_detection_center(sample_image):
    with FaceTracker(target_mode="center", stabilizer_preset="off", enable_gesture_lock=False) as tracker:
        result = tracker.track(sample_image)

        assert result.found is True
        h, w, _ = sample_image.shape

        # Verify pixel bounds
        assert 0 <= result.x < w
        assert 0 <= result.y < h

        # Verify normalized bounds
        assert 0.0 <= result.norm_x <= 1.0
        assert 0.0 <= result.norm_y <= 1.0

        # Verify bbox
        assert result.bbox is not None
        bx, by, bw, bh = result.bbox
        assert bw > 50 and bh > 50
        assert bx + bw <= w
        assert by + bh <= h

        # Verify bbox center matches (x, y)
        expected_cx = bx + bw // 2
        expected_cy = by + bh // 2
        assert abs(result.x - expected_cx) <= 1
        assert abs(result.y - expected_cy) <= 1

        # Verify keypoints
        expected_keys = {"right_eye", "left_eye", "nose_tip", "mouth_center", "right_ear", "left_ear"}
        assert expected_keys.issubset(result.keypoints.keys())

        # Verify subject id assigned
        assert result.subject_id is not None
        assert len(result.all_subjects) >= 1


def test_face_detection_nose(sample_image):
    with FaceTracker(target_mode="nose", stabilizer_preset="off", enable_gesture_lock=False) as tracker:
        result = tracker.track(sample_image)

        assert result.found is True
        nose_x, nose_y = result.keypoints["nose_tip"]
        assert result.x == nose_x
        assert result.y == nose_y


def test_face_detection_eyes_center(sample_image):
    with FaceTracker(target_mode="eyes_center", stabilizer_preset="off", enable_gesture_lock=False) as tracker:
        result = tracker.track(sample_image)

        assert result.found is True
        rx, ry = result.keypoints["right_eye"]
        lx, ly = result.keypoints["left_eye"]
        expected_x = (rx + lx) // 2
        expected_y = (ry + ly) // 2
        assert result.x == expected_x
        assert result.y == expected_y


def test_no_face_blank_image(blank_image):
    with FaceTracker(enable_gesture_lock=False) as tracker:
        result = tracker.track(blank_image)
        assert result.found is False
        assert result.bbox is None

        # Verify draw_pointer handles no-face frames cleanly
        annotated = tracker.draw_pointer(blank_image, result)
        assert annotated.shape == blank_image.shape


def test_draw_pointer_annotations(sample_image):
    with FaceTracker(target_mode="center", stabilizer_preset="smooth") as tracker:
        result = tracker.track(sample_image)
        annotated = tracker.draw_pointer(
            sample_image,
            result,
            show_hud=True,
            show_bbox=True,
            show_arrow=True,
            show_hands=True,
            fps=30.0,
        )

        assert annotated.shape == sample_image.shape
        assert not np.array_equal(annotated, sample_image)


def test_manual_lock_and_unlock(sample_image):
    with FaceTracker(target_mode="center", enable_gesture_lock=False) as tracker:
        result = tracker.track(sample_image)
        assert result.found is True
        sid = result.subject_id
        assert sid is not None
        assert not result.is_locked

        # Lock manually
        tracker.lock_subject(sid)
        res_locked = tracker.track(sample_image)
        assert res_locked.is_locked is True
        assert res_locked.subject_id == sid

        # Unlock manually
        tracker.unlock_subject()
        res_unlocked = tracker.track(sample_image)
        assert res_unlocked.is_locked is False


def test_gesture_lock_two_hands_up_and_cover(sample_image):
    """Simulate two hands up to lock, then covering face to unlock."""
    with FaceTracker(target_mode="center", enable_gesture_lock=True) as tracker:
        # Override required frames for fast testing
        tracker.gesture_manager.lock_required_frames = 2
        tracker.gesture_manager.unlock_required_frames = 2

        # 1. Initial track without hands
        res1 = tracker.track(sample_image)
        assert res1.found is True
        sid = res1.subject_id
        bx, by, bw, bh = res1.bbox
        fcx = bx + bw // 2

        # 2. Mock two hands up
        hand_left = HandInfo(
            landmarks=[(fcx - bw, by)] * 21,
            bbox=(fcx - bw - 20, by - 20, 40, 40),
            center=(fcx - bw, by),
            wrist=(fcx - bw, by + 10),
            confidence=0.9,
            is_left=True,
        )
        hand_right = HandInfo(
            landmarks=[(fcx + bw, by)] * 21,
            bbox=(fcx + bw - 20, by - 20, 40, 40),
            center=(fcx + bw, by),
            wrist=(fcx + bw, by + 10),
            confidence=0.9,
            is_left=False,
        )

        # Directly update gesture manager with mock hands
        for _ in range(2):
            tracker.gesture_manager.update([(sid, res1.bbox)], [hand_left, hand_right])

        assert tracker.gesture_manager.is_locked()
        assert tracker.gesture_manager.locked_subject_id == sid

        # Track frame now reflects locked state
        res_locked = tracker.track(sample_image)
        assert res_locked.is_locked is True
        assert res_locked.subject_id == sid

        # 3. Mock covering face with one hand
        hand_cover = HandInfo(
            landmarks=[(fcx, by + bh // 2)] * 21,
            bbox=(fcx - 30, by + bh // 2 - 30, 60, 60),
            center=(fcx, by + bh // 2),
            wrist=(fcx, by + bh // 2 + 10),
            confidence=0.9,
            is_left=False,
        )

        for _ in range(2):
            tracker.gesture_manager.update([(sid, res1.bbox)], [hand_cover])

        assert not tracker.gesture_manager.is_locked()

        # Track frame now reflects unlocked state
        res_unlocked = tracker.track(sample_image)
        assert res_unlocked.is_locked is False
