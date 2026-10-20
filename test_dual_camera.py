"""
Unit and integration tests for Dual Camera tracking, gesture triggers, Visual Re-ID,
and Automatic Master Handoff.
"""

from pathlib import Path
import math
import cv2
import numpy as np
import pytest

from trajectory_gestures import HandTrajectory, DualCameraGestureRecognizer, GestureEvent
from dual_camera import DualCameraCoordinator, CameraState
from face_tracker import FaceTrackResult, SubjectTrack
from stabilizer import FaceTrackStabilizer
from reid import AppearanceReID


@pytest.fixture(scope="session")
def sample_image():
    img_path = Path(__file__).parent / "sample_face.jpg"
    assert img_path.is_file(), f"Sample image not found at {img_path}"
    img = cv2.imread(str(img_path))
    assert img is not None
    return img


def test_single_camera_is_always_master_and_engaged():
    """Verify single camera rule: always master and always engaged."""
    coord = DualCameraCoordinator(num_cameras=1)
    assert len(coord.cameras) == 1
    assert "primary" in coord.cameras

    cam = coord.cameras["primary"]
    assert cam.is_engaged is True
    assert cam.is_master is True
    assert cam.is_single_cam is True

    event = GestureEvent(
        action="DISENGAGE_RIGHT",
        hand="right",
        is_master=False,
        timestamp=0.0,
        description="test",
    )
    coord.handle_gesture_event(event)

    # Must remain master and engaged
    assert cam.is_engaged is True
    assert cam.is_master is True


def test_dual_camera_right_engage_l_stroke():
    """Verify right hand L-shape engages right camera."""
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["right"].is_engaged = False

    t = 0.0
    pts = []
    for i in range(6):
        t += 0.05
        pts.append((100, 200 - i * 20, t))
    for i in range(1, 6):
        t += 0.05
        pts.append((100 + i * 16, 100, t))

    rec = DualCameraGestureRecognizer()
    event = None
    for pt in pts:
        ev = rec.update(
            right_hand_pt=(pt[0], pt[1]),
            left_hand_pt=None,
            face_bbox=(100, 80, 80, 80),
            timestamp=pt[2],
        )
        if ev:
            event = ev

    assert event is not None
    assert event.action == "ENGAGE_RIGHT"
    assert event.is_master is False

    coord.handle_gesture_event(event)
    assert coord.cameras["right"].is_engaged is True
    assert coord.cameras["right"].is_master is False


def test_dual_camera_right_engage_master_with_left_still():
    """Verify right hand L-shape + left hand held still engages right camera as MASTER."""
    coord = DualCameraCoordinator(num_cameras=2)

    t = 0.0
    rec = DualCameraGestureRecognizer()
    event = None

    for i in range(6):
        t += 0.05
        ev = rec.update(
            right_hand_pt=(100, 200 - i * 20),
            left_hand_pt=(40, 90),
            face_bbox=(70, 60, 60, 60),
            timestamp=t,
        )
        if ev:
            event = ev

    for i in range(1, 6):
        t += 0.05
        ev = rec.update(
            right_hand_pt=(100 + i * 16, 100),
            left_hand_pt=(40, 90),
            face_bbox=(70, 60, 60, 60),
            timestamp=t,
        )
        if ev:
            event = ev

    assert event is not None
    assert event.action == "ENGAGE_RIGHT_MASTER"
    assert event.is_master is True

    coord.handle_gesture_event(event)
    assert coord.cameras["right"].is_engaged is True
    assert coord.cameras["right"].is_master is True
    assert coord.cameras["left"].is_master is False


def test_dual_camera_right_disengage_circle():
    """Verify right hand circle disengages right camera and releases master."""
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["right"].is_engaged = True
    coord.cameras["right"].is_master = True

    rec = DualCameraGestureRecognizer()
    t = 0.0
    event = None

    angles = np.linspace(0, 2.2 * math.pi, 20)
    for a in angles:
        t += 0.05
        x = 150 + 35 * math.cos(a)
        y = 150 + 35 * math.sin(a)
        ev = rec.update(
            right_hand_pt=(x, y),
            left_hand_pt=None,
            face_bbox=(100, 100, 60, 60),
            timestamp=t,
        )
        if ev:
            event = ev

    assert event is not None
    assert event.action == "DISENGAGE_RIGHT"

    coord.handle_gesture_event(event)
    assert coord.cameras["right"].is_engaged is False
    assert coord.cameras["right"].is_master is False


def test_dual_camera_left_engage_and_disengage():
    """Verify left hand mirror L-shape and counter-clockwise circle control left camera."""
    coord = DualCameraCoordinator(num_cameras=2)
    rec = DualCameraGestureRecognizer()

    t = 0.0
    event_engage = None
    for i in range(6):
        t += 0.05
        ev = rec.update(
            right_hand_pt=None,
            left_hand_pt=(150, 200 - i * 20),
            face_bbox=(100, 80, 60, 60),
            timestamp=t,
        )
        if ev:
            event_engage = ev
    for i in range(1, 6):
        t += 0.05
        ev = rec.update(
            right_hand_pt=None,
            left_hand_pt=(150 - i * 16, 100),
            face_bbox=(100, 80, 60, 60),
            timestamp=t,
        )
        if ev:
            event_engage = ev

    assert event_engage is not None
    assert event_engage.action == "ENGAGE_LEFT"
    coord.handle_gesture_event(event_engage)
    assert coord.cameras["left"].is_engaged is True

    t += 1.5
    event_disengage = None
    angles = np.linspace(0, -2.2 * math.pi, 20)
    for a in angles:
        t += 0.05
        x = 100 + 35 * math.cos(a)
        y = 150 + 35 * math.sin(a)
        ev = rec.update(
            right_hand_pt=None,
            left_hand_pt=(x, y),
            face_bbox=(100, 100, 60, 60),
            timestamp=t,
        )
        if ev:
            event_disengage = ev

    assert event_disengage is not None
    assert event_disengage.action == "DISENGAGE_LEFT"
    coord.handle_gesture_event(event_disengage)
    assert coord.cameras["left"].is_engaged is False


def test_appearance_reid_signature(sample_image):
    """Verify AppearanceReID extracts discriminative signatures."""
    reid = AppearanceReID()
    bbox = (197, 221, 160, 160)

    sig1 = reid.extract_signature(sample_image, bbox)
    assert sig1 is not None
    assert len(sig1) == 16 * 8 * 2  # Face + Torso histograms

    # Same person with minor shift
    sig2 = reid.extract_signature(sample_image, (200, 223, 155, 155))
    sim_same = reid.compare(sig1, sig2)
    assert sim_same > 0.85

    # Completely different image
    dummy = np.zeros_like(sample_image)
    sig_dummy = reid.extract_signature(dummy, bbox)
    sim_diff = reid.compare(sig1, sig_dummy)
    assert sim_diff < 0.15


def test_master_follower_synchronization_with_reid(sample_image):
    """Verify follower camera synchronizes target using Visual Re-ID signature."""
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["left"].is_master = True
    coord.cameras["left"].is_engaged = True
    coord.cameras["right"].is_master = False
    coord.cameras["right"].is_engaged = True

    # Master (Left) is viewing sample_face.jpg
    coord.cameras["left"].last_frame = sample_image
    coord.cameras["left"].last_result = FaceTrackResult(
        found=True,
        x=277,
        y=301,
        norm_x=0.54,
        norm_y=0.58,
        bbox=(197, 221, 160, 160),
        subject_id=1,
    )

    # Follower (Right) also views sample_face.jpg with two candidates:
    # Subject #1 (matching sample face) and Subject #2 (black rectangle dummy)
    stab1 = FaceTrackStabilizer()
    stab2 = FaceTrackStabilizer()
    subj1 = SubjectTrack(id=1, bbox=(197, 221, 160, 160), target=(277, 301), confidence=0.9, keypoints={}, stabilizer=stab1)
    subj2 = SubjectTrack(id=2, bbox=(10, 10, 50, 50), target=(35, 35), confidence=0.9, keypoints={}, stabilizer=stab2)

    coord.cameras["right"].last_frame = sample_image
    coord.cameras["right"].last_result = FaceTrackResult(
        found=True,
        x=35,
        y=35,
        all_subjects=[subj2, subj1],
        subject_id=2,  # Originally pointing at Subject #2
    )

    coord.synchronize_and_handoff(
        master_state=coord.cameras["left"],
        follower_state=coord.cameras["right"],
        current_time=1.0,
    )

    # Follower should have re-identified and locked onto Subject #1
    assert coord.cameras["right"].last_result.subject_id == 1
    assert coord.cameras["right"].last_result.is_locked is True


def test_automatic_master_handoff(sample_image):
    """
    Verify automatic master handoff:
    When Master loses subject (moves out of Master's FoV),
    Follower detects the matching subject and automatically promotes to MASTER!
    """
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["left"].is_master = True
    coord.cameras["left"].is_engaged = True
    coord.cameras["right"].is_master = False
    coord.cameras["right"].is_engaged = True

    # Step 1: Master previously had sight of sample face and saved signature
    coord.cameras["left"].last_frame = sample_image
    coord.cameras["left"].last_result = FaceTrackResult(
        found=True,
        x=277,
        y=301,
        bbox=(197, 221, 160, 160),
        subject_id=1,
    )
    coord.synchronize_and_handoff(
        master_state=coord.cameras["left"],
        follower_state=coord.cameras["right"],
        current_time=1.0,
    )
    assert coord.target_signature is not None

    # Step 2: Subject EXITS Master's FoV -> Master now reports found=False
    coord.cameras["left"].last_result = FaceTrackResult(found=False)

    # Follower (Right) now sees the subject!
    stab = FaceTrackStabilizer()
    subj = SubjectTrack(id=5, bbox=(197, 221, 160, 160), target=(277, 301), confidence=0.9, keypoints={}, stabilizer=stab)
    coord.cameras["right"].last_frame = sample_image
    coord.cameras["right"].last_result = FaceTrackResult(
        found=True,
        all_subjects=[subj],
        subject_id=5,
    )

    # Step 3: Run synchronization -> Triggers Automatic Master Handoff!
    coord.synchronize_and_handoff(
        master_state=coord.cameras["left"],
        follower_state=coord.cameras["right"],
        current_time=2.0,
    )

    # Right Camera MUST be promoted to MASTER!
    assert coord.cameras["right"].is_master is True
    # Left Camera MUST be demoted to FOLLOWER!
    assert coord.cameras["left"].is_master is False
    assert coord.cameras["right"].last_result.is_locked is True
    assert "PROMOTED TO MASTER" in coord.cameras["right"].last_result.gesture_status


def test_side_by_side_rendering():
    """Verify dual camera side-by-side composite rendering."""
    coord = DualCameraCoordinator(num_cameras=2)
    frame_l = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_r = np.ones((480, 640, 3), dtype=np.uint8) * 100

    composite = coord.render_side_by_side({"left": frame_l, "right": frame_r})
    assert composite.shape[0] == 480
    assert composite.shape[1] == 1284
