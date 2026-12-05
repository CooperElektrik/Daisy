"""Interactive keyboard controller for the 4-servo animatronic eye.

Key bindings (no Enter required):
  1 / 2 : CH0 (EYE_X)     down / up
  3 / 4 : CH1 (EYE_Y)     down / up
  5 / 6 : CH2 (LID_UPPER) down / up
  7 / 8 : CH3 (LID_LOWER) down / up
  [ / ] : decrease / increase step size (degrees)
  c     : center all servos to 90 deg
  b     : quick blink
  r     : release all PWM channels (OFF)
  q     : quit
"""

from __future__ import annotations

import argparse
import sys
import termios
import tty

from servo_client import AnimatronicEyeClient

KEY_MAP: dict[str, tuple[str, int]] = {
    "1": ("eye_x", -1),
    "2": ("eye_x", +1),
    "3": ("eye_y", -1),
    "4": ("eye_y", +1),
    "5": ("lid_upper", -1),
    "6": ("lid_upper", +1),
    "7": ("lid_lower", -1),
    "8": ("lid_lower", +1),
}

STEP_PRESETS = [1.0, 2.0, 5.0, 10.0, 15.0]


def clamp(val: float, lo: float = 0.0, hi: float = 180.0) -> float:
    return max(lo, min(hi, val))


def render_status(angles: dict[str, float], step: float) -> None:
    sys.stdout.write(
        f"\rCH0 EYE_X={angles['eye_x']:5.1f}  "
        f"CH1 EYE_Y={angles['eye_y']:5.1f}  "
        f"CH2 LID_UP={angles['lid_upper']:5.1f}  "
        f"CH3 LID_LO={angles['lid_lower']:5.1f}  "
        f"| step={step:4.1f}°   "
    )
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="1-8 keyboard control for 4-servo eye")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--step", type=float, default=5.0, help="Initial step in degrees")
    args = parser.parse_args()

    step_idx = STEP_PRESETS.index(args.step) if args.step in STEP_PRESETS else 2
    step = args.step if args.step not in STEP_PRESETS else STEP_PRESETS[step_idx]

    with AnimatronicEyeClient(port=args.port, baud=args.baud) as eye:
        angles = eye.status() or {
            "eye_x": 90.0,
            "eye_y": 90.0,
            "lid_upper": 90.0,
            "lid_lower": 90.0,
        }

        print("Animatronic Eye Keyboard Control")
        print("  1/2: CH0 EYE_X (-/+)   3/4: CH1 EYE_Y (-/+)")
        print("  5/6: CH2 LID_UP (-/+)  7/8: CH3 LID_LO (-/+)")
        print("  [/]: step -/+   c: center   b: blink   r: off   q: quit\n")
        render_status(angles, step)

        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch in ("q", "\x03"):  # q or Ctrl+C
                    break
                if ch in KEY_MAP:
                    field, direction = KEY_MAP[ch]
                    angles[field] = clamp(angles[field] + direction * step)
                    eye.pose(**{field: angles[field]}, smooth=False)
                elif ch == "[":
                    step_idx = max(0, step_idx - 1)
                    step = STEP_PRESETS[step_idx]
                elif ch == "]":
                    step_idx = min(len(STEP_PRESETS) - 1, step_idx + 1)
                    step = STEP_PRESETS[step_idx]
                elif ch == "c":
                    eye.center(smooth=True)
                    angles = {k: 90.0 for k in angles}
                elif ch == "b":
                    eye.blink(
                        open_upper=angles["lid_upper"],
                        open_lower=angles["lid_lower"],
                    )
                elif ch == "r":
                    eye.off()
                render_status(angles, step)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            print("\nExited.")


if __name__ == "__main__":
    main()
