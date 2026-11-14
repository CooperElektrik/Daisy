"""
Unit tests for OneEuroFilter, PointStabilizer, BoxStabilizer, and FaceTrackStabilizer.
"""

import random
import numpy as np

from daisy import (
    BoxStabilizer,
    FaceTrackStabilizer,
    OneEuroFilter,
    PointStabilizer,
)


def test_one_euro_filter_noise_reduction():
    """Verify 1€ filter significantly reduces variance on noisy stationary input."""
    random.seed(42)
    filter_1e = OneEuroFilter(t0=0.0, x0=100.0, min_cutoff=0.5, beta=0.01)

    raw_values = []
    filtered_values = []

    dt = 1.0 / 30.0
    t = 0.0

    for _ in range(100):
        t += dt
        raw = 100.0 + random.gauss(0, 2.0)
        filtered = filter_1e.update(t, raw)
        raw_values.append(raw)
        filtered_values.append(filtered)

    raw_std = np.std(raw_values[20:])
    filtered_std = np.std(filtered_values[20:])
    assert filtered_std < raw_std * 0.35


def test_one_euro_filter_responsiveness_on_step():
    """Verify 1€ filter rapidly adapts during fast movement without lagging indefinitely."""
    filter_1e = OneEuroFilter(t0=0.0, x0=0.0, min_cutoff=1.2, beta=0.06)

    dt = 1.0 / 30.0
    t = 0.0

    for _ in range(15):
        t += dt
        filter_1e.update(t, 0.0)

    val = 0.0
    for _ in range(15):
        t += dt
        val = filter_1e.update(t, 200.0)

    assert abs(val - 200.0) < 10.0


def test_point_stabilizer_deadband():
    """Verify deadband eliminates micro-subpixel movements completely."""
    stabilizer = PointStabilizer(min_cutoff=1.2, beta=0.06, deadband=2.0)

    t = 0.0
    sx, sy = stabilizer.update(100.0, 100.0, timestamp=t)
    assert (sx, sy) == (100.0, 100.0)

    for _ in range(10):
        t += 0.033
        jitter_x = 100.0 + random.uniform(-0.8, 0.8)
        jitter_y = 100.0 + random.uniform(-0.8, 0.8)
        sx, sy = stabilizer.update(jitter_x, jitter_y, timestamp=t)
        assert sx == 100.0
        assert sy == 100.0


def test_box_stabilizer():
    """Verify BoxStabilizer maintains positive dimensions and suppresses box shaking."""
    box_stab = BoxStabilizer(min_cutoff=1.2, beta=0.06, deadband=0.8)

    t = 0.0
    base_box = (100, 150, 120, 140)

    for _ in range(30):
        t += 0.033
        jittered = (
            base_box[0] + random.randint(-3, 3),
            base_box[1] + random.randint(-3, 3),
            base_box[2] + random.randint(-2, 2),
            base_box[3] + random.randint(-2, 2),
        )
        bx, by, bw, bh = box_stab.update(jittered, timestamp=t)
        assert bw > 50 and bh > 50
        assert abs(bx - base_box[0]) <= 5
        assert abs(by - base_box[1]) <= 5


def test_face_track_stabilizer_coasting():
    """Verify coasting maintains tracking across momentary detection dropouts."""
    fts = FaceTrackStabilizer(max_lost_frames=3)

    t = 0.0
    for _ in range(5):
        t += 0.033
        tracked, _, _, _, _ = fts.stabilize(
            found=True,
            raw_x=200,
            raw_y=150,
            raw_bbox=(150, 100, 100, 100),
            raw_confidence=0.9,
            timestamp=t,
        )
        assert tracked is True

    # Drop frames 1..3: should coast with decaying confidence
    for _ in range(3):
        t += 0.033
        tracked, cx, cy, _, c_conf = fts.stabilize(
            found=False,
            raw_x=0,
            raw_y=0,
            raw_bbox=None,
            raw_confidence=0.0,
            timestamp=t,
        )
        assert tracked is True
        assert cx == 200 and cy == 150
        assert c_conf < 0.9

    # Drop frame 4: beyond max_lost_frames -> lost
    t += 0.033
    tracked, _, _, _, _ = fts.stabilize(
        found=False,
        raw_x=0,
        raw_y=0,
        raw_bbox=None,
        raw_confidence=0.0,
        timestamp=t,
    )
    assert tracked is False
