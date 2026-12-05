"""
Command-line interface and runner for Daisy face tracker.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import cv2

    from .tracker import FaceTracker


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value!r}")
    return parsed


def parse_args(argv: Optional[list] = None, prog: str = "daisy") -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Daisy: Real-time face center (x, y) tracker using MediaPipe.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        default=None,
        help="Requested webcam capture width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=_positive_int,
        default=None,
        help="Requested webcam capture height in pixels.",
    )
    parser.add_argument(
        "--fps",
        type=_positive_float,
        default=None,
        help="Requested webcam capture framerate (FPS).",
    )
    group.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to an input video file.",
    )
    group.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an input image file for single-frame tracking.",
    )
    group.add_argument(
        "--serial",
        type=str,
        default=None,
        help="Serial port for ESP32-CAM JPEG stream (e.g., /dev/ttyUSB0).",
    )
    parser.add_argument(
        "--baud",
        type=_positive_int,
        default=921600,
        help="Serial baudrate when using --serial (default: 921600).",
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Inference delegate: 'auto', 'cpu', or 'gpu' (falls back to CPU on error) (default: auto).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Minimum face detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        default=True,
        help="Horizontally flip webcam feed for mirror effect (default: True).",
    )
    parser.add_argument(
        "--no-flip",
        dest="flip",
        action="store_false",
        help="Disable horizontal mirror flip.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying a GUI window.",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Path to save the annotated output image or video.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process before exiting.",
    )
    parser.add_argument(
        "--print-coords",
        action="store_true",
        default=True,
        help="Print tracked (x, y) coordinates to console (default: True).",
    )
    parser.add_argument(
        "--no-print-coords",
        dest="print_coords",
        action="store_false",
        help="Suppress coordinate printing to console.",
    )
    return parser.parse_args(argv)


def _create_video_writer(output_path: str, cap: cv2.VideoCapture) -> cv2.VideoWriter:
    import cv2

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    stream_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, stream_fps, (width, height))


def process_image(args: argparse.Namespace, tracker: FaceTracker) -> int:
    import cv2

    from .overlay import draw_pointer

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        return 1

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Failed to read image: {image_path}", file=sys.stderr)
        return 1

    result = tracker.track(frame)
    if result.found:
        print(f"[FOUND] Subject #{result.subject_id} at ({result.x}, {result.y})")
        print(f"        Normalized: ({result.norm_x:.3f}, {result.norm_y:.3f})")
        print(f"        Confidence: {result.confidence * 100:.1f}%")
        print(f"        BBox (x, y, w, h): {result.bbox}")
    else:
        print("[NOT FOUND] No face detected in image.")

    annotated = draw_pointer(frame, result)
    save_path = args.save_output or f"output_{image_path.name}"
    cv2.imwrite(save_path, annotated)
    print(f"Saved annotated image to: {save_path}")

    if not args.headless:
        cv2.imshow("Daisy - Face Tracker", annotated)
        print("Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


def process_stream(args: argparse.Namespace, tracker: FaceTracker) -> int:
    import cv2

    from .overlay import draw_pointer

    if args.serial is not None:
        from .serial_capture import SerialCapture

        source = args.serial
        cap = SerialCapture(args.serial, baudrate=args.baud)
    else:
        source = args.video if args.video is not None else args.camera
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Unable to open video source: {source}", file=sys.stderr)
        return 1

    if args.video is None and args.serial is None:
        if args.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        if args.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if args.fps is not None:
            cap.set(cv2.CAP_PROP_FPS, args.fps)

    writer = _create_video_writer(args.save_output, cap) if (args.save_output and args.serial is None) else None
    frame_count = 0
    prev_time: Optional[float] = None
    last_process_time: Optional[float] = None
    min_frame_interval = (1.0 / args.fps) if (args.fps is not None and args.video is None) else 0.0
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            curr_time = time.time()
            if (
                min_frame_interval > 0.0
                and last_process_time is not None
                and (curr_time - last_process_time) < min_frame_interval
            ):
                if not args.headless:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        print("\nQuit requested by user.")
                        break
                continue

            if prev_time is not None:
                dt = curr_time - prev_time
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_time = curr_time
            last_process_time = curr_time
            frame_count += 1

            if args.flip and args.video is None:
                frame = cv2.flip(frame, 1)

            result = tracker.track(frame, timestamp=curr_time)
            annotated = draw_pointer(frame, result)

            if args.print_coords:
                pt_str = f"({result.x}, {result.y})" if result.found else "---"
                print(f"\rTarget: {pt_str} | FPS: {fps:.1f}", end="", flush=True)

            if writer is not None:
                writer.write(annotated)

            if not args.headless:
                cv2.imshow("Daisy - Face Tracker", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("\nQuit requested by user.")
                    break

            if args.max_frames and frame_count >= args.max_frames:
                print(f"\nReached max frames limit ({args.max_frames}).")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print()
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    from .tracker import FaceTracker

    with FaceTracker(
        min_detection_confidence=args.conf,
        delegate=args.device,
    ) as tracker:
        if args.image:
            return process_image(args, tracker)
        return process_stream(args, tracker)


if __name__ == "__main__":
    sys.exit(main())
