"""
Unit tests for the Daisy package exports and streamlined CLI.
"""

import pytest

import daisy
from daisy import cli


def test_daisy_module_exports():
    """Verify daisy exposes the streamlined face tracking API only."""
    expected = {
        "FaceTracker",
        "FaceTrackResult",
        "SubjectTrack",
        "ensure_face_model_exists",
        "OneEuroFilter",
        "PointStabilizer",
        "BoxStabilizer",
        "FaceTrackStabilizer",
        "__version__",
    }
    assert expected.issubset(set(daisy.__all__))
    for name in expected:
        assert hasattr(daisy, name)

    removed = [
        "DualCameraCoordinator",
        "DualCameraGestureRecognizer",
        "HandDetector",
        "GestureLockManager",
        "AppearanceReID",
        "AndroidCameraCapture",
        "STABILIZER_PRESETS",
        "is_thumbs_up",
        "is_peace_sign",
        "is_fully_opened_hand",
    ]
    for name in removed:
        assert not hasattr(daisy, name)


def test_daisy_cli_parse_args():
    """Verify daisy parse_args works with defaults and rejects removed flags."""
    args = cli.parse_args(["--headless", "--max-frames", "5", "--device", "cpu"])
    assert args.headless is True
    assert args.max_frames == 5
    assert args.camera == 0
    assert args.device == "cpu"

    for bad_flag in ("--cameras", "--virtual-dual", "--android-camera", "--smooth", "--target", "--stabilizer", "--gesture-lock"):
        with pytest.raises(SystemExit):
            cli.parse_args([bad_flag])
