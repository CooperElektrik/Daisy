"""
Unit and integration tests for Dual Camera tracking, gesture triggers, and master/follower logic.
"""

import math
import numpy as np
import pytest

from trajectory_gestures import HandTrajectory, DualCameraGestureRecognizer, GestureEvent
from dual_camera import DualCameraCoordinator, CameraState
from face_tracker import FaceTrackResult, SubjectTrack
from stabilizer import FaceTrackStabilizer


def test_single_camera_is_always_master_and_engaged():
    """Verify single camera rule: always master and always engaged."""
    coord = DualCameraCoordinator(num_cameras=1)
    assert len(coord.cameras) == 1
    assert "primary" in coord.cameras

    cam = coord.cameras["primary"]
    assert cam.is_engaged is True
    assert cam.is_master is True
    assert cam.is_single_cam is True

    # Attempt to disengage via gesture event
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

    # Simulate right hand L-shape: UP then RIGHT
    # Upward leg: (100, 200) -> (100, 100)
    # Rightward leg: (100, 100) -> (180, 100)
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

    # Right hand: L-stroke (UP then RIGHT)
    # Left hand: held still at (40, 90) above chest level (120)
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
    """
    Verify right hand counter-clockwise circle (person) / clockwise (camera)
    disengages right camera and releases master.
    """
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["right"].is_engaged = True
    coord.cameras["right"].is_master = True

    rec = DualCameraGestureRecognizer()
    t = 0.0
    event = None

    # Clockwise circle in camera coordinates (y down):
    # (cx + r*cos(a), cy + r*sin(a))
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
    # Right camera is now disengaged and master status released
    assert coord.cameras["right"].is_engaged is False
    assert coord.cameras["right"].is_master is False


def test_dual_camera_left_engage_and_disengage():
    """Verify left hand mirror L-shape and counter-clockwise circle control left camera."""
    coord = DualCameraCoordinator(num_cameras=2)
    rec = DualCameraGestureRecognizer()

    # 1. Engage Left Camera: Mirror L-shape (UP then LEFT)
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

    # 2. Disengage Left Camera: Clockwise circle (person) / Counter-clockwise (camera)
    t += 1.5  # past cooldown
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


def test_master_follower_synchronization():
    """Verify follower camera synchronizes target to match master's subject."""
    coord = DualCameraCoordinator(num_cameras=2)
    coord.cameras["left"].is_master = True
    coord.cameras["left"].is_engaged = True
    coord.cameras["right"].is_master = False
    coord.cameras["right"].is_engaged = True

    # Master (Left) is tracking Subject #1 at (320, 240) in 640x480 (norm: 0.5, 0.5)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    coord.cameras["left"].last_frame = dummy_frame
    coord.cameras["right"].last_frame = dummy_frame

    coord.cameras["left"].last_result = FaceTrackResult(
        found=True,
        x=320,
        y=240,
        norm_x=0.5,
        norm_y=0.5,
        subject_id=1,
    )

    # Follower (Right) sees two subjects: Subject #1 at (310, 245) and Subject #2 at (100, 100)
    stab1 = FaceTrackStabilizer()
    stab2 = FaceTrackStabilizer()
    subj1 = SubjectTrack(id=1, bbox=(260, 190, 100, 100), target=(310, 245), confidence=0.9, keypoints={}, stabilizer=stab1)
    subj2 = SubjectTrack(id=2, bbox=(50, 50, 100, 100), target=(100, 100), confidence=0.9, keypoints={}, stabilizer=stab2)

    coord.cameras["right"].last_result = FaceTrackResult(
        found=True,
        x=100,
        y=100,
        all_subjects=[subj1, subj2],
        subject_id=2,  # Originally defaulted to Subject #2
    )

    # Run synchronization
    coord.synchronize_follower(
        master_state=coord.cameras["left"],
        follower_state=coord.cameras["right"],
    )

    # Follower should have locked onto Subject #1 because it matches Master's normalized position
    assert coord.cameras["right"].last_result.subject_id == 1
    assert coord.cameras["right"].last_result.x == 310
    assert coord.cameras["right"].last_result.y == 245
    assert coord.cameras["right"].last_result.is_locked is True


def test_side_by_side_rendering():
    """Verify dual camera side-by-side composite rendering."""
    coord = DualCameraCoordinator(num_cameras=2)
    frame_l = np.zeros((480, 640, 3), dtype=np.uint8)
    frame_r = np.ones((480, 640, 3), dtype=np.uint8) * 100

    composite = coord.render_side_by_side({"left": frame_l, "right": frame_r})
    # Left (640) + Divider (4) + Right (640) = 1284 width
    assert composite.shape[0] == 480
    assert composite.shape[1] == 1284
