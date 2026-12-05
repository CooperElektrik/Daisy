"""Realistic animatronic eye controller driven by Daisy face tracking.

Models:
  1. Pushrod / crank linkage kinematics (arcsin compensation for servo horns).
  2. Decoupled 50 Hz servo interpolation (smooth even with ~12-15 FPS ESP32-CAM).
  3. Target hysteresis deadband to suppress low-res/JPEG bounding-box jitter.
  4. Gaze-coupled eyelids (upper/lower lids follow pitch) and periodic organic blinks.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import threading
import time
from pathlib import Path

# Allow running directly without installing Daisy globally
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2  # noqa: E402

from daisy.overlay import draw_pointer  # noqa: E402
from daisy.serial_capture import SerialCapture  # noqa: E402
from daisy.tracker import FaceTracker  # noqa: E402
from servo_client import AnimatronicEyeClient  # noqa: E402


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def gaze_to_servo_deg(
    norm: float,
    min_deg: float = 20.0,
    max_deg: float = 160.0,
    invert: bool = False,
    linkage_gain: float = 0.85,
) -> float:
    """Map normalized [0.0, 1.0] gaze to servo degrees with pushrod arcsin compensation."""
    u = (clamp(norm, 0.0, 1.0) - 0.5) * 2.0  # [-1.0, 1.0]
    if invert:
        u = -u

    if linkage_gain > 0.0:
        g = clamp(linkage_gain, 0.05, 0.99)
        scaled = math.asin(clamp(g * u, -1.0, 1.0)) / math.asin(g)
    else:
        scaled = u

    center = 0.5 * (min_deg + max_deg)
    half_span = 0.5 * (max_deg - min_deg)
    return clamp(center + scaled * half_span, min_deg, max_deg)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realistic Daisy-driven animatronic eye with pushrod kinematics."
    )
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Servo serial port")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baudrate (default: 921600)")
    parser.add_argument(
        "--esp-cam",
        action="store_true",
        help="Use ESP32-CAM over serial (--port) instead of laptop webcam",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--conf", type=float, default=0.5, help="Min detection confidence")
    parser.add_argument("--flip", action="store_true", default=True, help="Mirror webcam feed")
    parser.add_argument("--no-flip", dest="flip", action="store_false")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window")

    # Mechanical limits (conservative defaults for pushrod travel)
    parser.add_argument("--x-min", type=float, default=20.0, help="Min degree for EYE_X")
    parser.add_argument("--x-max", type=float, default=160.0, help="Max degree for EYE_X")
    parser.add_argument("--y-min", type=float, default=25.0, help="Min degree for EYE_Y")
    parser.add_argument("--y-max", type=float, default=155.0, help="Max degree for EYE_Y")
    parser.add_argument("--invert-x", action="store_true", help="Invert X axis direction")
    parser.add_argument("--invert-y", action="store_true", help="Invert Y axis direction")
    parser.add_argument(
        "--linkage-gain",
        type=float,
        default=0.85,
        help="Pushrod arcsin compensation gain in (0, 0.99], or 0 for linear (default: 0.85)",
    )

    # Eye dynamics & jitter suppression
    parser.add_argument(
        "--saccade-rate",
        type=float,
        default=10.0,
        help="Exponential eye-tracking responsiveness (default: 10.0)",
    )
    parser.add_argument(
        "--target-deadband",
        type=float,
        default=1.5,
        help="Ignore target changes smaller than this (deg) to stop fixation jitter (default: 1.5)",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=0.4,
        help="Minimum servo output delta before sending serial update (default: 0.4)",
    )
    parser.add_argument(
        "--servo-hz",
        type=float,
        default=50.0,
        help="Servo interpolation loop rate in Hz (default: 50.0)",
    )
    parser.add_argument("--no-blink", action="store_true", help="Disable automatic organic blinks")
    parser.add_argument("--no-lid-follow", action="store_true", help="Disable eyelid pitch coupling")
    parser.add_argument("--lid-open-upper", type=float, default=90.0)
    parser.add_argument("--lid-open-lower", type=float, default=90.0)
    parser.add_argument("--lid-closed-upper", type=float, default=135.0)
    parser.add_argument("--lid-closed-lower", type=float, default=45.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.esp_cam:
        cap = SerialCapture(args.port, baudrate=args.baud)
        if not cap.isOpened() or cap._serial is None:
            print(f"Error: Unable to open ESP32-CAM serial port: {args.port}", file=sys.stderr)
            return 1
        eye = AnimatronicEyeClient(ser=cap._serial, wait_ack=False)
        cap._serial.write(b"STREAM ON\n")
    else:
        source = args.video if args.video is not None else args.camera
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Unable to open video source: {source}", file=sys.stderr)
            return 1
        eye = AnimatronicEyeClient(port=args.port, baud=args.baud)

    x_center = 0.5 * (args.x_min + args.x_max)
    y_center = 0.5 * (args.y_min + args.y_max)

    state_lock = threading.Lock()
    serial_lock = threading.Lock()
    stop_event = threading.Event()

    shared = {
        "target_x": x_center,
        "target_y": y_center,
        "last_face_at": time.time(),
        "frame": None,
        "eof": False,
    }

    def capture_worker(tracker: FaceTracker) -> None:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret or frame is None:
                with state_lock:
                    shared["eof"] = True
                break

            now = time.time()
            if args.flip and args.video is None:
                frame = cv2.flip(frame, 1)

            result = tracker.track(frame, timestamp=now)
            annotated = draw_pointer(frame, result)

            with state_lock:
                if result.found:
                    shared["last_face_at"] = now
                    new_x = gaze_to_servo_deg(
                        result.norm_x, args.x_min, args.x_max, args.invert_x, args.linkage_gain
                    )
                    new_y = gaze_to_servo_deg(
                        result.norm_y, args.y_min, args.y_max, args.invert_y, args.linkage_gain
                    )
                    # Hysteresis deadband prevents 1-2px CIF/JPEG box noise from twitching servos
                    if math.hypot(new_x - shared["target_x"], new_y - shared["target_y"]) >= args.target_deadband:
                        shared["target_x"] = new_x
                        shared["target_y"] = new_y
                shared["frame"] = annotated

    cur_x, cur_y = x_center, y_center
    sent_x, sent_y = x_center, y_center
    sent_u, sent_l = args.lid_open_upper, args.lid_open_lower

    prev_time = time.time()
    next_blink_at = prev_time + random.uniform(2.5, 5.5)
    blink_until = 0.0
    tick_period = 1.0 / max(10.0, args.servo_hz)

    with eye, FaceTracker(
        min_detection_confidence=args.conf,
        delegate=args.device,
    ) as tracker:
        eye.center(smooth=not args.esp_cam)
        worker = threading.Thread(target=capture_worker, args=(tracker,), daemon=True)
        worker.start()

        try:
            while not stop_event.is_set():
                loop_start = time.time()
                dt = clamp(loop_start - prev_time, 0.001, 0.1)
                prev_time = loop_start

                with state_lock:
                    if shared["eof"]:
                        break
                    target_x = shared["target_x"]
                    target_y = shared["target_y"]
                    last_face_at = shared["last_face_at"]
                    annotated = shared["frame"]

                if loop_start - last_face_at > 2.5:
                    target_x, target_y = x_center, y_center

                # Smooth 50 Hz interpolation regardless of camera FPS
                alpha = 1.0 - math.exp(-args.saccade_rate * dt)
                cur_x += (target_x - cur_x) * alpha
                cur_y += (target_y - cur_y) * alpha

                # Eyelid pitch coupling + periodic blink
                if not args.no_blink and loop_start >= next_blink_at and blink_until == 0.0:
                    blink_until = loop_start + 0.09
                if blink_until > 0.0 and loop_start < blink_until:
                    lid_u = args.lid_closed_upper
                    lid_l = args.lid_closed_lower
                else:
                    if blink_until > 0.0:
                        blink_until = 0.0
                        next_blink_at = loop_start + random.uniform(2.8, 6.0)
                    pitch_offset = 0.0 if args.no_lid_follow else (cur_y - y_center) * 0.25
                    lid_u = clamp(args.lid_open_upper - pitch_offset, 0.0, 180.0)
                    lid_l = clamp(args.lid_open_lower + pitch_offset * 0.6, 0.0, 180.0)

                if (
                    abs(cur_x - sent_x) >= args.deadband
                    or abs(cur_y - sent_y) >= args.deadband
                    or abs(lid_u - sent_u) >= args.deadband
                    or abs(lid_l - sent_l) >= args.deadband
                ):
                    with serial_lock:
                        eye.pose(
                            eye_x=cur_x,
                            eye_y=cur_y,
                            lid_upper=lid_u,
                            lid_lower=lid_l,
                            smooth=False,
                        )
                    sent_x, sent_y, sent_u, sent_l = cur_x, cur_y, lid_u, lid_l

                if not args.headless and annotated is not None:
                    hud = f"EYE ({cur_x:5.1f}, {cur_y:5.1f}) | LIDS ({lid_u:5.1f}, {lid_l:5.1f})"
                    disp = annotated.copy()
                    cv2.putText(
                        disp,
                        hud,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Daisy -> Realistic Animatronic Eye", disp)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break

                elapsed = time.time() - loop_start
                if elapsed < tick_period:
                    time.sleep(tick_period - elapsed)
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            worker.join(timeout=1.0)
            print("\nCentering eye and closing...")
            with serial_lock:
                if args.esp_cam and cap._serial is not None and cap._serial.is_open:
                    cap._serial.write(b"STREAM OFF\n")
                    time.sleep(0.05)
                eye.center(smooth=not args.esp_cam)
            cap.release()
            if not args.headless:
                cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
