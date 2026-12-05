"""Serial JPEG stream reader compatible with cv2.VideoCapture."""

from __future__ import annotations

import struct
from typing import Optional, Tuple

import cv2
import numpy as np
import serial

FRAME_MAGIC = b"\xaa\x55\xaa\x55"
MAX_FRAME_BYTES = 1_000_000
READ_CHUNK_BYTES = 16384
MAX_BUFFER_BYTES = 2 * 1024 * 1024


class SerialCapture:
    """Read length-prefixed JPEG frames from a serial port like cv2.VideoCapture."""

    def __init__(self, port: str, baudrate: int = 921600, timeout: float = 2.0) -> None:
        self._port = port
        self._baudrate = baudrate
        self._width = 0
        self._height = 0
        self._buf = bytearray()
        self._serial: Optional[serial.Serial] = None
        try:
            self._serial = serial.Serial(port, baudrate=baudrate, timeout=timeout)
            self._serial.reset_input_buffer()
        except serial.SerialException:
            self._serial = None

    def isOpened(self) -> bool:
        return self._serial is not None and self._serial.is_open

    def _fill_buffer(self, min_bytes: int = 1) -> bool:
        """Read available bytes in bulk to minimize Python syscall overhead."""
        assert self._serial is not None
        waiting = self._serial.in_waiting
        to_read = max(min_bytes, min(READ_CHUNK_BYTES, waiting))
        chunk = self._serial.read(to_read)
        if not chunk:
            return False
        self._buf.extend(chunk)
        if len(self._buf) > MAX_BUFFER_BYTES:
            # Keep only the tail if the buffer ever grew too large
            del self._buf[: len(self._buf) - MAX_BUFFER_BYTES // 2]
        return True

    def _extract_latest_payload(self) -> Optional[bytes]:
        """Extract the newest complete frame payload currently in the buffer."""
        magic_len = len(FRAME_MAGIC)
        latest_payload: Optional[bytes] = None

        while True:
            idx = self._buf.find(FRAME_MAGIC)
            if idx == -1:
                # Preserve up to (magic_len - 1) trailing bytes for split magic
                if len(self._buf) >= magic_len:
                    del self._buf[: len(self._buf) - (magic_len - 1)]
                break

            if idx > 0:
                del self._buf[:idx]

            if len(self._buf) < magic_len + 4:
                break

            (frame_len,) = struct.unpack_from("<I", self._buf, magic_len)
            if frame_len == 0 or frame_len > MAX_FRAME_BYTES:
                del self._buf[:magic_len]
                continue

            total_len = magic_len + 4 + frame_len
            if len(self._buf) < total_len:
                break

            latest_payload = bytes(self._buf[magic_len + 4 : total_len])
            del self._buf[:total_len]

        return latest_payload

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.isOpened():
            return False, None

        decode_failures = 0
        while decode_failures < 5:
            # Drain any already-queued bytes first so we can jump to the newest frame
            if self._serial is not None and self._serial.in_waiting > 0:
                self._fill_buffer(1)

            payload = self._extract_latest_payload()
            if payload is not None:
                buf = np.frombuffer(payload, dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if frame is not None:
                    self._height, self._width = frame.shape[:2]
                    return True, frame
                decode_failures += 1
                continue

            if not self._fill_buffer(1):
                return False, None

        return False, None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop_id == cv2.CAP_PROP_FPS:
            return 25.0
        return 0.0

    def release(self) -> None:
        if self._serial is not None and self._serial.is_open:
            self._serial.close()
        self._serial = None
        self._buf.clear()
