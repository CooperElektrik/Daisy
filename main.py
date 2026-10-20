#!/usr/bin/env python3
"""
MediaPipe Face Tracker & Targeting with 1€ Stabilization, Multi-Subject Tracking,
and Dual-Camera Gesture-Based Control.

Gestures:
    * Right hand moves UP then RIGHT (L-shape) -> Engage Right Camera.
    * Right hand L-shape with Left hand held still -> Engage Right Camera as MASTER.
    * Right hand moves in counter-clockwise circle (person) -> Disengage Right Camera.
    * Left hand moves UP then LEFT (mirror L-shape) -> Engage Left Camera.
    * Left hand mirror L-shape with Right hand held still -> Engage Left Camera as MASTER.
    * Left hand moves in clockwise circle (person) -> Disengage Left Camera.

Single Camera Rule:
    * If only 1 camera is active, it is ALWAYS MASTER and ALWAYS ENGAGED.
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from face_tracker import FaceTracker, FaceTrackResult, STABILIZER_PRESETS
from dual_camera import DualCameraCoordinator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track faces and point at coordinates (x, y) with 1€ stabilization & dual-camera gesture controls."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Primary/single webcam device index (default: 0).",
    )
    group.add_argument(
        "--cameras",
        type=int,
        nargs=2,
        default=None,
        metavar=("LEFT", "RIGHT"),
        help="Device indices for dual cameras (e.g. --cameras 0 1).",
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

    parser.add_argument(
        "--virtual-dual",
        action="store_true",
        help="Simulate dual cameras from a single webcam for testing dual-camera gestures.",
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=["center", "nose", "eyes_center"],
        default="center",
        help="Point to track on the face (default: center).",
    )
    parser.add_argument(
        "--stabilizer",
        type=str,
        choices=list(STABILIZER_PRESETS.keys()),
        default="smooth",
        help="Stabilization preset: 'smooth', 'cinematic', 'responsive', or 'off'.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Compute device for inference: 'auto' (GPU for heavy models + CPU for detector), "
             "'gpu' (force GPU), or 'cpu' (force CPU) (default: auto).",
    )
    parser.add_argument(
        "--gesture-lock",
        action="store_true",
        default=True,
        help="Enable gesture locking (2 hands up to lock, cover face to unlock) (default: True).",
    )
    parser.add_argument(
        "--no-gesture-lock",
        dest="gesture_lock",
        action="store_false",
        help="Disable gesture locking.",
    )
    parser.add_argument(
        "--min-cutoff",
        type=float,
        default=None,
        help="Custom 1€ filter minimum cutoff frequency in Hz.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Custom 1€ filter speed coefficient.",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=None,
        help="Deadband threshold in pixels.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Minimum face detection confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.6,
        help="Legacy EMA smoothing factor (default: 0.6).",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        default=True,
        help="Horizontally flip video feed for mirror effect (default: True).",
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
        help="Run without displaying a GUI window (prints coordinates to stdout).",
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
    return parser.parse_args()


def process_image(args: argparse.Namespace, tracker: FaceTracker):
    """Process a single image, locate face, point at (x, y), and display/save."""
    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Error: Failed to read image: {image_path}", file=sys.stderr)
        sys.exit(1)

    result = tracker.track(frame)
    if result.found:
        lock_str = " [LOCKED]" if result.is_locked else ""
        print(f"[FOUND] Subject #{result.subject_id}{lock_str} at Target (x, y): ({result.x}, {result.y})")
        print(f"        Normalized: ({result.norm_x:.3f}, {result.norm_y:.3f})")
        print(f"        Confidence: {result.confidence * 100:.1f}%")
        print(f"        BBox (x, y, w, h): {result.bbox}")
        print(f"        Subjects Count: {len(result.all_subjects)}")
    else:
        print("[NOT FOUND] No face detected in image.")

    annotated = tracker.draw_pointer(frame, result)

    save_path = args.save_output or f"output_{image_path.name}"
    cv2.imwrite(save_path, annotated)
    print(f"Saved annotated image with (x, y) pointer to: {save_path}")

    if not args.headless:
        cv2.imshow("MediaPipe Face Tracker - Point at (x, y)", annotated)
        print("Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_cameras(args: argparse.Namespace):
    """Main camera loop supporting Single Camera and Dual Camera tracking."""
    # Determine camera configuration
    is_dual = (args.cameras is not None) or args.virtual_dual
    num_cameras = 2 if is_dual else 1

    coordinator = DualCameraCoordinator(num_cameras=num_cameras)

    tracker_params = dict(
        min_detection_confidence=args.conf,
        target_mode=args.target,
        smoothing=args.smooth,
        stabilizer_preset=args.stabilizer,
        min_cutoff=args.min_cutoff,
        beta=args.beta,
        deadband=args.deadband,
        enable_gesture_lock=args.gesture_lock,
        delegate=args.device,
    )

    trackers: Dict[str, FaceTracker] = {}
    caps: Dict[str, cv2.VideoCapture] = {}

    if not is_dual:
        # Single Camera mode: Always Master, Always Engaged
        trackers["primary"] = FaceTracker(**tracker_params)
        source = args.video if args.video else args.camera
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Unable to open video source: {source}", file=sys.stderr)
            sys.exit(1)
        caps["primary"] = cap

    else:
        # Dual Camera mode
        trackers["left"] = FaceTracker(**tracker_params)
        trackers["right"] = FaceTracker(**tracker_params)

        if args.virtual_dual:
            source = args.video if args.video else args.camera
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"Error: Unable to open video source: {source}", file=sys.stderr)
                sys.exit(1)
            caps["virtual_source"] = cap
        else:
            left_src, right_src = args.cameras
            cap_l = cv2.VideoCapture(left_src)
            cap_r = cv2.VideoCapture(right_src)
            if not cap_l.isOpened() or not cap_r.isOpened():
                print(f"Error: Unable to open dual cameras ({left_src}, {right_src})", file=sys.stderr)
                sys.exit(1)
            caps["left"] = cap_l
            caps["right"] = cap_r

    writer = None
    if args.save_output:
        # Save output video setup
        w_out = 1284 if is_dual else 640
        h_out = 480
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_output, fourcc, 30.0, (w_out, h_out))

    print("=" * 72)
    if num_cameras == 1:
        print(" [SINGLE CAMERA MODE] Always MASTER and Always ENGAGED")
    else:
        print(" [DUAL CAMERA MODE] Independent Engage / Disengage & Master-Follower")
        print(" GESTURES:")
        print("   - Right Hand UP then RIGHT (L)   -> Engage Right Camera")
        print("   - Right Hand L + Left Hand STILL -> Engage Right Camera as MASTER")
        print("   - Right Hand Circle (CCW person) -> Disengage Right Camera")
        print("   - Left Hand UP then LEFT (L)    -> Engage Left Camera")
        print("   - Left Hand L + Right Hand STILL -> Engage Left Camera as MASTER")
        print("   - Left Hand Circle (CW person)   -> Disengage Left Camera")
    print(" CONTROLS: '1'/'l' = Left Engage, '2'/'r' = Right Engage, 'm' = Master, 'q' = Quit")
    print("=" * 72)

    frame_count = 0
    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            curr_time = time.time()
            dt = curr_time - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_time = curr_time
            frame_count += 1

            frame_dict: Dict[str, np.ndarray] = {}

            if not is_dual:
                ret, frame = caps["primary"].read()
                if not ret:
                    break
                if args.flip and args.video is None:
                    frame = cv2.flip(frame, 1)
                frame_dict["primary"] = frame
            elif args.virtual_dual:
                ret, raw_frame = caps["virtual_source"].read()
                if not ret:
                    break
                if args.flip and args.video is None:
                    raw_frame = cv2.flip(raw_frame, 1)
                # Generate two viewpoints from single physical camera
                h, w, _ = raw_frame.shape
                # Left viewpoint: zoomed slightly toward left
                w_crop = int(w * 0.85)
                frame_l = cv2.resize(raw_frame[:, :w_crop], (w, h))
                # Right viewpoint: zoomed slightly toward right
                frame_r = cv2.resize(raw_frame[:, w - w_crop:], (w, h))
                frame_dict["left"] = frame_l
                frame_dict["right"] = frame_r
            else:
                ret_l, frame_l = caps["left"].read()
                ret_r, frame_r = caps["right"].read()
                if not ret_l or not ret_r:
                    break
                if args.flip:
                    frame_l = cv2.flip(frame_l, 1)
                    frame_r = cv2.flip(frame_r, 1)
                frame_dict["left"] = frame_l
                frame_dict["right"] = frame_r

            # Process frames through coordinator
            processed = coordinator.process_frames(frame_dict, trackers, timestamp=curr_time)

            # Build composite image
            annotated_dict = {k: v[0] for k, v in processed.items()}
            composite = coordinator.render_side_by_side(annotated_dict)

            # Terminal progress logging
            if args.print_coords:
                status_parts = []
                for role_key, cam in coordinator.cameras.items():
                    role = "MASTER" if cam.is_master else ("ENGAGED" if cam.is_engaged else "DISENGAGED")
                    res = cam.last_result
                    pt_str = f"({res.x}, {res.y})" if res and res.found and cam.is_engaged else "---"
                    status_parts.append(f"{cam.name}: [{role}] @ {pt_str}")
                print(f"\r{' | '.join(status_parts)} | FPS: {fps:.1f}", end="", flush=True)

            if writer is not None:
                writer.write(composite)

            if not args.headless:
                cv2.imshow("MediaPipe Face Tracker - Dual Camera Tracking", composite)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("\nQuit requested by user.")
                    break
                elif key in (ord("1"), ord("l")) and is_dual:
                    # Toggle Left Camera engage
                    coordinator.cameras["left"].is_engaged = not coordinator.cameras["left"].is_engaged
                    status = "ENGAGED" if coordinator.cameras["left"].is_engaged else "DISENGAGED"
                    coordinator.notify(f"MANUAL: LEFT CAMERA {status}")
                elif key in (ord("2"), ord("r")) and is_dual:
                    # Toggle Right Camera engage
                    coordinator.cameras["right"].is_engaged = not coordinator.cameras["right"].is_engaged
                    status = "ENGAGED" if coordinator.cameras["right"].is_engaged else "DISENGAGED"
                    coordinator.notify(f"MANUAL: RIGHT CAMERA {status}")
                elif key == ord("m") and is_dual:
                    # Toggle Master camera
                    if coordinator.cameras["left"].is_master:
                        coordinator.cameras["left"].is_master = False
                        coordinator.cameras["right"].is_master = True
                        coordinator.notify("MANUAL: RIGHT CAMERA IS MASTER")
                    else:
                        coordinator.cameras["right"].is_master = False
                        coordinator.cameras["left"].is_master = True
                        coordinator.notify("MANUAL: LEFT CAMERA IS MASTER")

            if args.max_frames and frame_count >= args.max_frames:
                print(f"\nReached max frames limit ({args.max_frames}).")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print()
        for cap in caps.values():
            cap.release()
        for tracker in trackers.values():
            tracker.close()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        print("Camera processing finished.")


def main():
    args = parse_args()
    if args.image:
        tracker = FaceTracker(
            min_detection_confidence=args.conf,
            target_mode=args.target,
            smoothing=args.smooth,
            stabilizer_preset=args.stabilizer,
            enable_gesture_lock=args.gesture_lock,
            delegate=args.device,
        )
        with tracker:
            process_image(args, tracker)
    else:
        process_cameras(args)


if __name__ == "__main__":
    main()
