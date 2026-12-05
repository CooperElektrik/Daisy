"""Python serial controller for the 4-servo animatronic eye on ESP32-CAM + PCA9685."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import serial


@dataclass(frozen=True)
class EyeChannelMap:
    """PCA9685 channel assignments for the 4-servo animatronic eye."""

    eye_x: int = 0      # Eyeball horizontal (yaw)
    eye_y: int = 1      # Eyeball vertical (pitch)
    lid_upper: int = 2  # Upper eyelid
    lid_lower: int = 3  # Lower eyelid


class AnimatronicEyeClient:
    """Controls the 4-channel PCA9685 servo firmware over UART."""

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 921600,
        channels: EyeChannelMap = EyeChannelMap(),
        timeout: float = 0.5,
        ser: serial.Serial | None = None,
        wait_ack: bool = True,
    ) -> None:
        self.channels = channels
        self._owns_serial = ser is None
        self._wait_ack = wait_ack
        if ser is not None:
            self._ser = ser
        else:
            self._ser = serial.Serial(port, baud, timeout=timeout)
            time.sleep(0.25)
        self._angles: list[float] = [90.0, 90.0, 90.0, 90.0]

    def close(self) -> None:
        if self._owns_serial and self._ser.is_open:
            self._ser.close()

    def __enter__(self) -> AnimatronicEyeClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _send(self, cmd: str, wait_prefix: str | None = "OK", max_wait: float = 5.0) -> list[str]:
        self._ser.write((cmd.strip() + "\n").encode("utf-8"))
        if not self._wait_ack:
            return []
        lines: list[str] = []
        deadline = time.time() + max_wait
        while time.time() < deadline:
            raw = self._ser.readline().decode("utf-8", errors="replace").strip()
            if not raw:
                continue
            lines.append(raw)
            if raw.startswith("ERR"):
                raise RuntimeError(f"Firmware error for '{cmd}': {raw}")
            if wait_prefix and raw.startswith(wait_prefix):
                break
        return lines

    def scan(self) -> list[str]:
        return self._send("SCAN", wait_prefix="PCA9685", max_wait=2.0)

    def status(self) -> dict[str, float]:
        lines = self._send("STATUS", wait_prefix="CH0=", max_wait=2.0)
        if not lines:
            return {}
        parts = lines[-1].split()
        vals = [float(p.split("=")[1]) for p in parts]
        self._angles = vals
        return {
            "eye_x": vals[self.channels.eye_x],
            "eye_y": vals[self.channels.eye_y],
            "lid_upper": vals[self.channels.lid_upper],
            "lid_lower": vals[self.channels.lid_lower],
        }

    def off(self) -> None:
        self._send("OFF", wait_prefix="OK ALL_OFF", max_wait=2.0)

    def pose(
        self,
        eye_x: float | None = None,
        eye_y: float | None = None,
        lid_upper: float | None = None,
        lid_lower: float | None = None,
        smooth: bool = True,
    ) -> None:
        """Move any subset of the 4 servos simultaneously, keeping others at their current angle."""
        targets = list(self._angles)
        if eye_x is not None:
            targets[self.channels.eye_x] = eye_x
        if eye_y is not None:
            targets[self.channels.eye_y] = eye_y
        if lid_upper is not None:
            targets[self.channels.lid_upper] = lid_upper
        if lid_lower is not None:
            targets[self.channels.lid_lower] = lid_lower

        cmd = "POSE" if smooth else "FAST"
        payload = f"{cmd} {targets[0]:.1f} {targets[1]:.1f} {targets[2]:.1f} {targets[3]:.1f}"
        self._send(payload, wait_prefix=f"OK {cmd}", max_wait=5.0)
        self._angles = [max(0.0, min(180.0, v)) for v in targets]

    def look_at(self, x_deg: float, y_deg: float, smooth: bool = True) -> None:
        self.pose(eye_x=x_deg, eye_y=y_deg, smooth=smooth)

    def set_eyelids(self, upper_deg: float, lower_deg: float, smooth: bool = True) -> None:
        self.pose(lid_upper=upper_deg, lid_lower=lower_deg, smooth=smooth)

    def center(self, smooth: bool = True) -> None:
        self.pose(eye_x=90.0, eye_y=90.0, lid_upper=90.0, lid_lower=90.0, smooth=smooth)

    def blink(
        self,
        open_upper: float = 90.0,
        open_lower: float = 90.0,
        closed_upper: float = 135.0,
        closed_lower: float = 45.0,
        hold_s: float = 0.08,
    ) -> None:
        self.set_eyelids(closed_upper, closed_lower, smooth=False)
        time.sleep(hold_s)
        self.set_eyelids(open_upper, open_lower, smooth=False)

    def sweep_all(self) -> list[str]:
        lines = self._send("SWEEP ALL", wait_prefix="SWEEP_ALL_DONE", max_wait=12.0)
        self._angles = [90.0, 90.0, 90.0, 90.0]
        return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Control 4-servo animatronic eye over serial")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=921600)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sweep-all", help="Synchronized 0->180->0->90 sweep on all 4 channels")
    sub.add_parser("center", help="Center eyeball and eyelids to 90 deg")
    sub.add_parser("blink", help="Quick eyelid blink")
    sub.add_parser("status", help="Read current angles")
    sub.add_parser("off", help="Release all PWM channels")

    look_p = sub.add_parser("look", help="Move eyeball (eye_x, eye_y)")
    look_p.add_argument("x", type=float)
    look_p.add_argument("y", type=float)
    look_p.add_argument("--fast", action="store_true")

    lids_p = sub.add_parser("lids", help="Move eyelids (lid_upper, lid_lower)")
    lids_p.add_argument("upper", type=float)
    lids_p.add_argument("lower", type=float)
    lids_p.add_argument("--fast", action="store_true")

    pose_p = sub.add_parser("pose", help="Move all 4 channels: eye_x eye_y lid_upper lid_lower")
    pose_p.add_argument("eye_x", type=float)
    pose_p.add_argument("eye_y", type=float)
    pose_p.add_argument("lid_upper", type=float)
    pose_p.add_argument("lid_lower", type=float)
    pose_p.add_argument("--fast", action="store_true")

    args = parser.parse_args()
    with AnimatronicEyeClient(port=args.port, baud=args.baud) as eye:
        if args.cmd == "sweep-all":
            print("\n".join(eye.sweep_all()))
        elif args.cmd == "center":
            eye.center()
        elif args.cmd == "blink":
            eye.blink()
        elif args.cmd == "status":
            print(eye.status())
        elif args.cmd == "off":
            eye.off()
        elif args.cmd == "look":
            eye.look_at(args.x, args.y, smooth=not args.fast)
        elif args.cmd == "lids":
            eye.set_eyelids(args.upper, args.lower, smooth=not args.fast)
        elif args.cmd == "pose":
            eye.pose(args.eye_x, args.eye_y, args.lid_upper, args.lid_lower, smooth=not args.fast)


if __name__ == "__main__":
    main()
