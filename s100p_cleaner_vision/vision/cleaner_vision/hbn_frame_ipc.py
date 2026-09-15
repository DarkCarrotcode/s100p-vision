from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import socket
import struct
from typing import Any, Protocol

from .v4l2_capture import FramePacket


FRAME_PROTOCOL = "cleaner.hbn-nv12-frame/1.0"
CAMERA_ROLES = frozenset({"front_left", "front", "front_right", "rear"})
HEADER_PREFIX_BYTES = 4
MAXIMUM_HEADER_BYTES = 4096
MAXIMUM_FRAME_BYTES = 32 * 1024 * 1024
MAXIMUM_RECV_BYTES = 1024 * 1024
FORBIDDEN_MCU_SOCKET = PurePosixPath("/run/cleaner-mcu/command.sock")
_REQUIRED_FIELDS = frozenset({
    "protocol",
    "role",
    "channel_id",
    "sequence",
    "capture_monotonic_ns",
    "timestamp_source",
    "hardware_synchronized",
    "width",
    "height",
    "pixel_format",
    "stride_y",
    "stride_uv",
    "payload_bytes",
})


def _plain_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _bounded_text(value: Any, name: str, *, maximum: int = 64) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"{name} must be non-empty and at most {maximum} characters")
    return value


@dataclass(frozen=True)
class HbnNv12FrameHeader:
    role: str
    channel_id: str
    sequence: int
    capture_monotonic_ns: int
    timestamp_source: str
    hardware_synchronized: bool
    width: int
    height: int
    stride_y: int
    stride_uv: int
    payload_bytes: int

    @classmethod
    def from_mapping(cls, payload: Any) -> "HbnNv12FrameHeader":
        if not isinstance(payload, dict) or set(payload) != _REQUIRED_FIELDS:
            raise ValueError("HBN frame header fields do not match the strict protocol")
        if payload["protocol"] != FRAME_PROTOCOL:
            raise ValueError("unsupported HBN frame protocol")
        role = _bounded_text(payload["role"], "role")
        if role not in CAMERA_ROLES:
            raise ValueError("unsupported camera role")
        channel_id = _bounded_text(payload["channel_id"], "channel_id")
        sequence = _plain_int(payload["sequence"], "sequence")
        capture_ns = _plain_int(
            payload["capture_monotonic_ns"], "capture_monotonic_ns", minimum=1
        )
        timestamp_source = _bounded_text(
            payload["timestamp_source"], "timestamp_source", maximum=32
        )
        if timestamp_source not in {"host_monotonic", "vin_hardware"}:
            raise ValueError("unsupported timestamp_source")
        synchronized = payload["hardware_synchronized"]
        if not isinstance(synchronized, bool):
            raise ValueError("hardware_synchronized must be a boolean")
        if synchronized and timestamp_source != "vin_hardware":
            raise ValueError("hardware synchronization requires a VIN hardware timestamp")
        width = _plain_int(payload["width"], "width", minimum=2)
        height = _plain_int(payload["height"], "height", minimum=2)
        if width > 8192 or height > 8192 or width % 2 or height % 2:
            raise ValueError("NV12 dimensions must be even and no larger than 8192")
        if payload["pixel_format"] != "NV12":
            raise ValueError("HBN IPC accepts only NV12")
        stride_y = _plain_int(payload["stride_y"], "stride_y", minimum=width)
        stride_uv = _plain_int(payload["stride_uv"], "stride_uv", minimum=width)
        expected_bytes = stride_y * height + stride_uv * (height // 2)
        payload_bytes = _plain_int(payload["payload_bytes"], "payload_bytes", minimum=1)
        if payload_bytes != expected_bytes:
            raise ValueError("NV12 payload_bytes does not match dimensions and strides")
        if payload_bytes > MAXIMUM_FRAME_BYTES:
            raise ValueError("NV12 frame exceeds the bounded IPC payload")
        return cls(
            role=role,
            channel_id=channel_id,
            sequence=sequence,
            capture_monotonic_ns=capture_ns,
            timestamp_source=timestamp_source,
            hardware_synchronized=synchronized,
            width=width,
            height=height,
            stride_y=stride_y,
            stride_uv=stride_uv,
            payload_bytes=payload_bytes,
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "protocol": FRAME_PROTOCOL,
            "role": self.role,
            "channel_id": self.channel_id,
            "sequence": self.sequence,
            "capture_monotonic_ns": self.capture_monotonic_ns,
            "timestamp_source": self.timestamp_source,
            "hardware_synchronized": self.hardware_synchronized,
            "width": self.width,
            "height": self.height,
            "pixel_format": "NV12",
            "stride_y": self.stride_y,
            "stride_uv": self.stride_uv,
            "payload_bytes": self.payload_bytes,
        }


@dataclass(frozen=True)
class HbnNv12Frame:
    header: HbnNv12FrameHeader
    payload: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes) or len(self.payload) != self.header.payload_bytes:
            raise ValueError("NV12 payload length does not match its header")

    def to_bgr_packet(self) -> FramePacket:
        return FramePacket(
            role=self.header.role,
            channel_id=self.header.channel_id,
            sequence=self.header.sequence,
            capture_monotonic_ns=self.header.capture_monotonic_ns,
            frame=nv12_to_bgr(self.header, self.payload),
        )


def encode_frame(frame: HbnNv12Frame) -> bytes:
    header = json.dumps(
        frame.header.to_mapping(), ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if not header or len(header) > MAXIMUM_HEADER_BYTES:
        raise ValueError("encoded HBN frame header exceeds the protocol limit")
    return struct.pack(">I", len(header)) + header + frame.payload


class HbnFrameDecoder:
    """Incrementally decode bounded HBN frame records from a Unix byte stream."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._expected_header_bytes: int | None = None
        self._header: HbnNv12FrameHeader | None = None

    def feed(self, chunk: bytes) -> list[HbnNv12Frame]:
        if not isinstance(chunk, bytes):
            raise TypeError("IPC chunk must be bytes")
        self._buffer.extend(chunk)
        decoded: list[HbnNv12Frame] = []
        while True:
            if self._expected_header_bytes is None:
                if len(self._buffer) < HEADER_PREFIX_BYTES:
                    break
                self._expected_header_bytes = struct.unpack(">I", self._buffer[:4])[0]
                del self._buffer[:4]
                if not 1 <= self._expected_header_bytes <= MAXIMUM_HEADER_BYTES:
                    raise ValueError("invalid HBN frame header length")
            if self._header is None:
                if len(self._buffer) < self._expected_header_bytes:
                    break
                raw_header = bytes(self._buffer[: self._expected_header_bytes])
                del self._buffer[: self._expected_header_bytes]
                try:
                    mapping = json.loads(raw_header.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError("invalid HBN frame JSON header") from exc
                self._header = HbnNv12FrameHeader.from_mapping(mapping)
            if len(self._buffer) < self._header.payload_bytes:
                break
            payload = bytes(self._buffer[: self._header.payload_bytes])
            del self._buffer[: self._header.payload_bytes]
            decoded.append(HbnNv12Frame(self._header, payload))
            self._expected_header_bytes = None
            self._header = None
        return decoded

    def finish(self) -> None:
        if self._buffer or self._expected_header_bytes is not None or self._header is not None:
            raise ValueError("truncated HBN frame stream")


class _ByteReceiver(Protocol):
    def recv(self, maximum_bytes: int) -> bytes: ...
    def close(self) -> None: ...


class HbnFrameReceiver:
    """Receive fail-closed frames and enforce monotonic lineage per camera."""

    def __init__(self, receiver: _ByteReceiver) -> None:
        self._receiver = receiver
        self._decoder = HbnFrameDecoder()
        self._last_sequence = {role: -1 for role in CAMERA_ROLES}
        self._last_timestamp = {role: -1 for role in CAMERA_ROLES}
        self._failed = False

    def receive(self) -> list[HbnNv12Frame]:
        if self._failed:
            raise RuntimeError("HBN frame receiver is closed after a protocol failure")
        try:
            chunk = self._receiver.recv(MAXIMUM_RECV_BYTES)
            if not isinstance(chunk, bytes):
                raise TypeError("socket recv must return bytes")
            if not chunk:
                self._decoder.finish()
                raise EOFError("HBN frame producer closed the stream")
            frames = self._decoder.feed(chunk)
            next_sequences = dict(self._last_sequence)
            next_timestamps = dict(self._last_timestamp)
            for frame in frames:
                header = frame.header
                if header.sequence <= next_sequences[header.role]:
                    raise ValueError("HBN sequence must increase strictly per camera role")
                if header.capture_monotonic_ns <= next_timestamps[header.role]:
                    raise ValueError("HBN timestamp must increase strictly per camera role")
                next_sequences[header.role] = header.sequence
                next_timestamps[header.role] = header.capture_monotonic_ns
            self._last_sequence = next_sequences
            self._last_timestamp = next_timestamps
            return frames
        except Exception:
            self._failed = True
            self._receiver.close()
            raise

    def close(self) -> None:
        if not self._failed:
            self._failed = True
            self._receiver.close()


class UnixHbnFrameSource:
    """Connect cleaner-vision to the dedicated native HBN frame socket."""

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 1.0) -> None:
        path = PurePosixPath(str(socket_path))
        if not path.is_absolute():
            raise ValueError("HBN frame socket path must be absolute")
        if path == FORBIDDEN_MCU_SOCKET:
            raise ValueError("MCU command socket cannot be used as a vision frame socket")
        encoded = str(path).encode("utf-8")
        if not encoded or len(encoded) > 100:
            raise ValueError("HBN frame socket path is empty or too long")
        if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool):
            raise ValueError("socket timeout must be numeric")
        timeout = float(timeout_s)
        if not 0.0 < timeout <= 60.0:
            raise ValueError("socket timeout must be in (0, 60]")
        self.socket_path = path
        self.timeout_s = timeout
        self._socket: socket.socket | None = None
        self._receiver: HbnFrameReceiver | None = None

    def connect(self) -> None:
        if self._socket is not None:
            raise RuntimeError("HBN frame source is already connected")
        stream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stream.settimeout(self.timeout_s)
        try:
            stream.connect(str(self.socket_path))
        except Exception:
            stream.close()
            raise
        self._socket = stream
        self._receiver = HbnFrameReceiver(stream)

    def receive(self) -> list[HbnNv12Frame]:
        if self._receiver is None:
            raise RuntimeError("HBN frame source is not connected")
        return self._receiver.receive()

    def close(self) -> None:
        if self._receiver is not None:
            self._receiver.close()
        elif self._socket is not None:
            self._socket.close()
        self._receiver = None
        self._socket = None

    def __enter__(self) -> "UnixHbnFrameSource":
        self.connect()
        return self

    def __exit__(self, _kind: Any, _value: Any, _traceback: Any) -> None:
        self.close()


def nv12_to_bgr(header: HbnNv12FrameHeader, payload: bytes) -> Any:
    if len(payload) != header.payload_bytes:
        raise ValueError("NV12 payload length does not match its header")
    import cv2
    import numpy as np

    raw = np.frombuffer(payload, dtype=np.uint8)
    y_bytes = header.stride_y * header.height
    y = raw[:y_bytes].reshape(header.height, header.stride_y)[:, : header.width]
    uv = raw[y_bytes:].reshape(header.height // 2, header.stride_uv)[:, : header.width]
    contiguous = np.concatenate((y.reshape(-1), uv.reshape(-1))).reshape(
        header.height * 3 // 2, header.width
    )
    return cv2.cvtColor(contiguous, cv2.COLOR_YUV2BGR_NV12)
