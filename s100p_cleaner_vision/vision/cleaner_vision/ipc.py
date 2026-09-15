from __future__ import annotations

import socket
from pathlib import Path

from .protocol import FrameDetections


DEFAULT_SOCKET = Path("/run/cleaner-vision/detections.sock")


class UnixDatagramPublisher:
    """Publish bounded metadata only to the dedicated vision bus."""

    def __init__(self, path: str | Path = DEFAULT_SOCKET, max_payload_bytes: int = 60_000) -> None:
        self.path = Path(path)
        if self.path == Path("/run/cleaner-mcu/command.sock"):
            raise ValueError("the MCU command socket cannot be used as a vision bus")
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")
        self.max_payload_bytes = int(max_payload_bytes)

    def encode(self, event: FrameDetections, allowed_classes: dict[int, str] | None = None) -> bytes:
        payload = event.to_json(allowed_classes).encode("utf-8")
        if len(payload) > self.max_payload_bytes:
            raise ValueError("vision metadata exceeds the configured datagram limit")
        return payload

    def publish(self, event: FrameDetections, allowed_classes: dict[int, str] | None = None) -> int:
        payload = self.encode(event, allowed_classes)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            return client.sendto(payload, str(self.path))
        finally:
            client.close()

