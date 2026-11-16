"""
Unit tests for the Daisy package exports and streamlined CLI.
"""

import subprocess
import sys

import pytest

import daisy
from daisy import cli


def test_daisy_module_exports():
    """Verify daisy exposes the streamlined face tracking API only."""
    expected = {
        "Detection",
        "FaceTracker",
        "FaceTrackResult",
        "SubjectTrack",
        "draw_pointer",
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
    args = cli.parse_args(
        [
            "--headless",
            "--max-frames",
            "5",
            "--device",
            "cpu",
            "--width",
            "1280",
            "--height",
            "720",
            "--fps",
            "60",
        ]
    )
    assert args.headless is True
    assert args.max_frames == 5
    assert args.camera == 0
    assert args.device == "cpu"
    assert args.width == 1280
    assert args.height == 720
    assert args.fps == 60.0

    for bad_flag in ("--cameras", "--virtual-dual", "--android-camera", "--smooth", "--target", "--stabilizer", "--gesture-lock"):
        with pytest.raises(SystemExit):
            cli.parse_args([bad_flag])

    for bad_dim in (["--width", "0"], ["--height", "-480"], ["--fps", "0"], ["--fps", "-30"]):
        with pytest.raises(SystemExit):
            cli.parse_args(bad_dim)


def test_daisy_cli_missing_image_returns_error_code(tmp_path):
    """Verify CLI returns exit code 1 rather than raising on missing image."""
    missing = tmp_path / "does_not_exist.jpg"
    assert cli.main(["--image", str(missing), "--headless"]) == 1


def test_daisy_cli_parse_args_skips_heavy_imports():
    """Verify argument parsing does not eagerly import cv2, mediapipe, or numpy."""
    code = (
        "import sys; "
        "from daisy.cli import parse_args; "
        "parse_args(['--headless']); "
        "loaded = [m for m in ('cv2', 'mediapipe', 'numpy') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_daisy_cli_camera_resolution_sets_capture_props(monkeypatch):
    """Verify process_stream applies --width and --height to camera VideoCapture."""
    import cv2

    set_calls = []

    class FakeCapture:
        def isOpened(self):
            return True

        def set(self, prop, value):
            set_calls.append((prop, value))
            return True

        def read(self):
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda source: FakeCapture())
    args = cli.parse_args(["--headless", "--width", "1280", "--height", "720", "--fps", "60"])
    rc = cli.process_stream(args, tracker=None)
    assert rc == 0
    assert (cv2.CAP_PROP_FRAME_WIDTH, 1280) in set_calls
    assert (cv2.CAP_PROP_FRAME_HEIGHT, 720) in set_calls
    assert (cv2.CAP_PROP_FPS, 60.0) in set_calls


def test_daisy_cli_fps_throttles_when_camera_ignores_cap_prop(monkeypatch):
    """Verify process_stream software-paces processing to --fps when capture runs faster."""
    import cv2
    import numpy as np

    from daisy.types import FaceTrackResult

    dummy_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    reads = {"count": 0}

    class FastFakeCapture:
        def isOpened(self):
            return True

        def set(self, prop, value):
            return False  # Simulate driver ignoring CAP_PROP_FPS

        def read(self):
            reads["count"] += 1
            if reads["count"] <= 6:
                return True, dummy_frame
            return False, None

        def release(self):
            pass

    class FakeTracker:
        def __init__(self):
            self.calls = 0

        def track(self, frame, timestamp=None):
            self.calls += 1
            return FaceTrackResult(found=False)

    # Advance simulated time by 0.05s per read (20 FPS), while --fps is 5 (0.2s interval).
    times = iter([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: FastFakeCapture())
    monkeypatch.setattr(cli.time, "time", lambda: next(times))

    tracker = FakeTracker()
    args = cli.parse_args(["--headless", "--fps", "5", "--no-print-coords"])
    rc = cli.process_stream(args, tracker=tracker)
    assert rc == 0
    assert tracker.calls == 2
