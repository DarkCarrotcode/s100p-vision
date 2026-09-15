from __future__ import annotations

from dataclasses import dataclass
import json
import struct
import time
from typing import Any
import zlib


PROTOCOL = "cleaner.interboard/1.0"
MAGIC = b"CLNR"
VERSION = 1
MAXIMUM_PAYLOAD_BYTES = 64 * 1024
_HEADER = struct.Struct(">4sBII")
_KINDS = frozenset({
    "hello",
    "heartbeat",
    "app.request",
    "app.response",
    "lower.command",
    "ack",
    "nack",
    "status",
})
_SENDERS = frozenset({"jetson", "s100p"})


def _bounded_text(value: Any, label: str, maximum: int = 96) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise ValueError(f"{label} must be bounded non-empty text")
    return value


@dataclass(frozen=True)
class InterboardMessage:
    sender: str
    kind: str
    sequence: int
    request_id: str
    sent_at_ms: int
    payload: dict[str, Any]

    @classmethod
    def from_mapping(cls, value: Any) -> "InterboardMessage":
        fields = {
            "protocol", "sender", "kind", "sequence", "request_id",
            "sent_at_ms", "payload",
        }
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError("interboard message fields do not match the strict schema")
        if value["protocol"] != PROTOCOL:
            raise ValueError("unsupported interboard protocol")
        sender = _bounded_text(value["sender"], "sender", 16)
        if sender not in _SENDERS:
            raise ValueError("unsupported interboard sender")
        kind = _bounded_text(value["kind"], "kind", 32)
        if kind not in _KINDS:
            raise ValueError("unsupported interboard message kind")
        sequence = value["sequence"]
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or not 0 <= sequence <= 0xFFFFFFFF
        ):
            raise ValueError("sequence must be an unsigned 32-bit integer")
        request_id = _bounded_text(value["request_id"], "request_id", 96)
        sent_at_ms = value["sent_at_ms"]
        if (
            not isinstance(sent_at_ms, int)
            or isinstance(sent_at_ms, bool)
            or sent_at_ms < 0
        ):
            raise ValueError("sent_at_ms must be a nonnegative integer")
        payload = value["payload"]
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        return cls(sender, kind, sequence, request_id, sent_at_ms, payload)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "sender": self.sender,
            "kind": self.kind,
            "sequence": self.sequence,
            "request_id": self.request_id,
            "sent_at_ms": self.sent_at_ms,
            "payload": self.payload,
        }


def make_message(
    *, sender: str, kind: str, sequence: int, request_id: str,
    payload: dict[str, Any], sent_at_ms: int | None = None,
) -> InterboardMessage:
    return InterboardMessage.from_mapping({
        "protocol": PROTOCOL,
        "sender": sender,
        "kind": kind,
        "sequence": sequence,
        "request_id": request_id,
        "sent_at_ms": int(time.time() * 1000) if sent_at_ms is None else sent_at_ms,
        "payload": payload,
    })


def encode_message(message: InterboardMessage) -> bytes:
    payload = json.dumps(
        message.to_mapping(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(payload) > MAXIMUM_PAYLOAD_BYTES:
        raise ValueError("interboard payload exceeds the 64 KiB limit")
    prefix = struct.pack(">BI", VERSION, len(payload))
    checksum = zlib.crc32(prefix + payload) & 0xFFFFFFFF
    return _HEADER.pack(MAGIC, VERSION, len(payload), checksum) + payload


class InterboardDecoder:
    """Incremental fail-closed UART decoder with bounded magic re-synchronization."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.discarded_bytes = 0

    def feed(self, chunk: bytes) -> list[InterboardMessage]:
        if not isinstance(chunk, bytes):
            raise TypeError("UART decoder input must be bytes")
        self._buffer.extend(chunk)
        messages: list[InterboardMessage] = []
        while True:
            start = self._buffer.find(MAGIC)
            if start < 0:
                keep = min(len(self._buffer), len(MAGIC) - 1)
                self.discarded_bytes += len(self._buffer) - keep
                if keep:
                    self._buffer[:] = self._buffer[-keep:]
                else:
                    self._buffer.clear()
                break
            if start:
                self.discarded_bytes += start
                del self._buffer[:start]
            if len(self._buffer) < _HEADER.size:
                break
            magic, version, length, expected_crc = _HEADER.unpack_from(self._buffer)
            assert magic == MAGIC
            if version != VERSION:
                del self._buffer[0]
                self.discarded_bytes += 1
                continue
            if length > MAXIMUM_PAYLOAD_BYTES:
                del self._buffer[0]
                self.discarded_bytes += 1
                continue
            record_size = _HEADER.size + length
            if len(self._buffer) < record_size:
                break
            payload = bytes(self._buffer[_HEADER.size:record_size])
            actual_crc = zlib.crc32(struct.pack(">BI", version, length) + payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                del self._buffer[0]
                self.discarded_bytes += 1
                continue
            del self._buffer[:record_size]
            try:
                value = json.loads(payload.decode("utf-8"))
                messages.append(InterboardMessage.from_mapping(value))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"invalid CRC-verified interboard JSON: {exc}") from exc
        return messages

    def finish(self) -> None:
        if self._buffer:
            raise ValueError("truncated interboard frame at end of stream")
