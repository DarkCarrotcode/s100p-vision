from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import stat
import termios
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

from .interboard_protocol import (
    InterboardDecoder,
    InterboardMessage,
    encode_message,
    make_message,
)


ALLOWED_REQUESTS = {
    ("GET", "/v1/health"),
    ("GET", "/v1/actions"),
    ("POST", "/v1/semantic/plan"),
    ("POST", "/v1/command"),
    ("POST", "/v1/safety/stop"),
}
BAUD_CONSTANTS = {115200: termios.B115200, 921600: termios.B921600}


def validate_app_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"method", "path", "body"}:
        raise ValueError("app.request payload must contain only method/path/body")
    method, path, body = payload["method"], payload["path"], payload["body"]
    if not isinstance(method, str) or not isinstance(path, str):
        raise ValueError("app.request method and path must be strings")
    method = method.upper()
    if (method, path) not in ALLOWED_REQUESTS:
        raise ValueError("APP route is not allowed on the pin link")
    if method == "GET":
        if body is not None:
            raise ValueError("GET app.request body must be null")
    elif not isinstance(body, dict):
        raise ValueError("POST app.request body must be an object")
    return {"method": method, "path": path, "body": body}


class CleanerAiClient:
    def __init__(self, base_url: str, token: str, *, timeout_s: float = 75.0) -> None:
        if base_url != "http://127.0.0.1:8088":
            raise ValueError("interboard bridge may call only the board-local cleaner-ai API")
        if not token:
            raise ValueError("CLEANER_APP_TOKEN is required")
        self.base_url = base_url
        self.token = token
        self.timeout_s = timeout_s

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        item = validate_app_request(request)
        data = None
        headers = {"Authorization": f"Bearer {self.token}"}
        if item["method"] == "POST":
            data = json.dumps(item["body"], ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        outbound = urllib.request.Request(
            self.base_url + item["path"], data=data, headers=headers,
            method=item["method"],
        )
        try:
            with urllib.request.urlopen(outbound, timeout=self.timeout_s) as response:
                raw = response.read(128 * 1024 + 1)
                status_code = response.status
        except urllib.error.HTTPError as exc:
            raw = exc.read(128 * 1024 + 1)
            status_code = exc.code
        if len(raw) > 128 * 1024:
            raise RuntimeError("cleaner-ai response exceeds the bridge limit")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("cleaner-ai returned invalid JSON") from exc
        if not isinstance(body, dict):
            raise RuntimeError("cleaner-ai response must be an object")
        return {"status_code": status_code, "body": body}


class BridgeProcessor:
    """Pure message policy used by both the real UART loop and tests."""

    def __init__(self, client: CleanerAiClient, *, cache_size: int = 256) -> None:
        self.client = client
        self.cache_size = cache_size
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def process_app_request(self, message: InterboardMessage) -> dict[str, Any]:
        if message.sender != "jetson" or message.kind != "app.request":
            raise ValueError("only Jetson app.request messages enter cleaner-ai")
        cached = self._cache.get(message.request_id)
        if cached is not None:
            self._cache.move_to_end(message.request_id)
            return cached
        request = validate_app_request(message.payload)
        result = self.client.call(request)
        self._cache[message.request_id] = result
        self._cache.move_to_end(message.request_id)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result


def uart_preflight(device: str) -> dict[str, Any]:
    path = Path(device)
    result: dict[str, Any] = {
        "schema": "cleaner.interboard-uart-preflight/1.0",
        "device": device,
        "exists": path.exists(),
        "character_device": False,
        "console_conflict": device == "/dev/ttyS0",
        "kernel_uart_registered": None,
        "ready": False,
        "motion_authorized": False,
    }
    if path.exists():
        result["character_device"] = stat.S_ISCHR(path.stat().st_mode)
    if device.startswith("/dev/ttyS") and device[9:].isdigit():
        index = int(device[9:])
        try:
            rows = Path("/proc/tty/driver/serial").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            match = next((row for row in rows if row.startswith(f"{index}:")), "")
            result["kernel_uart_registered"] = bool(match and "uart:unknown" not in match)
        except OSError:
            result["kernel_uart_registered"] = False
    result["ready"] = bool(
        result["exists"]
        and result["character_device"]
        and not result["console_conflict"]
        and result["kernel_uart_registered"] is not False
    )
    return result


def open_uart(device: str, baud: int) -> int:
    if baud not in BAUD_CONSTANTS:
        raise ValueError("only 115200 and 921600 baud are supported")
    check = uart_preflight(device)
    if not check["ready"]:
        raise RuntimeError("UART preflight is closed: " + json.dumps(check, sort_keys=True))
    descriptor = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attributes = termios.tcgetattr(descriptor)
    attributes[0] = 0
    attributes[1] = 0
    attributes[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attributes[3] = 0
    attributes[4] = BAUD_CONSTANTS[baud]
    attributes[5] = BAUD_CONSTANTS[baud]
    attributes[6][termios.VMIN] = 0
    attributes[6][termios.VTIME] = 1
    termios.tcsetattr(descriptor, termios.TCSANOW, attributes)
    termios.tcflush(descriptor, termios.TCIOFLUSH)
    return descriptor


class UartBridge:
    def __init__(
        self, descriptor: int, processor: BridgeProcessor, *, heartbeat_s: float = 0.2
    ) -> None:
        self.descriptor = descriptor
        self.processor = processor
        self.heartbeat_s = heartbeat_s
        self.decoder = InterboardDecoder()
        self._sequence = int(time.time()) & 0xFFFFFFFF
        self._last_heartbeat = 0.0
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cleaner-api")
        self._pending: dict[Future[dict[str, Any]], InterboardMessage] = {}
        self._inflight_request_ids: set[str] = set()
        self._unacked: dict[tuple[str, str], tuple[bytes, float, int]] = {}

    def _send(
        self, kind: str, request_id: str, payload: dict[str, Any], *, reliable: bool = False
    ) -> None:
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        record = encode_message(make_message(
            sender="s100p", kind=kind, sequence=self._sequence,
            request_id=request_id, payload=payload,
        ))
        view = memoryview(record)
        while view:
            _, writable, _ = select.select([], [self.descriptor], [], 1.0)
            if not writable:
                raise TimeoutError("UART transmit stalled")
            sent = os.write(self.descriptor, view)
            view = view[sent:]
        if reliable:
            self._unacked[(request_id, kind)] = (record, time.monotonic(), 0)

    def _accept(self, message: InterboardMessage) -> None:
        if message.sender != "jetson":
            self._send("nack", message.request_id, {"error": "unexpected sender"})
            return
        if message.kind == "heartbeat":
            self._send("ack", message.request_id, {"received_kind": "heartbeat"})
            return
        if message.kind == "ack":
            received_kind = message.payload.get("received_kind")
            if isinstance(received_kind, str):
                self._unacked.pop((message.request_id, received_kind), None)
            return
        if message.kind != "app.request":
            self._send("nack", message.request_id, {"error": "unsupported inbound kind"})
            return
        try:
            validate_app_request(message.payload)
        except ValueError as exc:
            self._send("nack", message.request_id, {"error": str(exc)})
            return
        self._send("ack", message.request_id, {"received_kind": "app.request"})
        if message.request_id in self._inflight_request_ids:
            return
        future = self._pool.submit(self.processor.process_app_request, message)
        self._pending[future] = message
        self._inflight_request_ids.add(message.request_id)

    def _finish_requests(self) -> None:
        for future, message in tuple(self._pending.items()):
            if not future.done():
                continue
            del self._pending[future]
            self._inflight_request_ids.discard(message.request_id)
            try:
                result = future.result()
                self._send("app.response", message.request_id, result, reliable=True)
                command = result.get("body", {}).get("lower_controller_command")
                if isinstance(command, dict):
                    self._send(
                        "lower.command", message.request_id, {"command": command},
                        reliable=True,
                    )
            except Exception as exc:
                self._send("nack", message.request_id, {
                    "error": f"{type(exc).__name__}: {exc}"
                })

    def _retry_unacknowledged(self) -> None:
        now = time.monotonic()
        for key, (record, sent_at, retries) in tuple(self._unacked.items()):
            if now - sent_at < 0.25:
                continue
            if retries >= 3:
                del self._unacked[key]
                continue
            view = memoryview(record)
            while view:
                _, writable, _ = select.select([], [self.descriptor], [], 1.0)
                if not writable:
                    break
                sent = os.write(self.descriptor, view)
                view = view[sent:]
            self._unacked[key] = (record, now, retries + 1)

    def run(self) -> None:
        self._send("hello", "link-start", {
            "endpoint": "s100p", "api": "cleaner-ai-localhost",
            "motion_authorized": False,
        })
        try:
            while True:
                readable, _, _ = select.select([self.descriptor], [], [], 0.05)
                if readable:
                    chunk = os.read(self.descriptor, 65536)
                    if chunk:
                        for message in self.decoder.feed(chunk):
                            self._accept(message)
                self._finish_requests()
                self._retry_unacknowledged()
                now = time.monotonic()
                if now - self._last_heartbeat >= self.heartbeat_s:
                    self._send("heartbeat", "heartbeat", {
                        "pending_requests": len(self._pending),
                        "motion_authorized": False,
                    })
                    self._last_heartbeat = now
        finally:
            self._pool.shutdown(wait=False, cancel_futures=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cleaner-interboard")
    parser.add_argument("--device", default=os.getenv("CLEANER_INTERBOARD_DEVICE", "/dev/ttyS2"))
    parser.add_argument("--baud", type=int, default=int(os.getenv("CLEANER_INTERBOARD_BAUD", "115200")))
    parser.add_argument("--api-base", default=os.getenv("CLEANER_INTERBOARD_API_BASE", "http://127.0.0.1:8088"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    check = uart_preflight(args.device)
    if args.preflight_only:
        print(json.dumps(check, ensure_ascii=False, sort_keys=True))
        return 0 if check["ready"] else 2
    token = os.getenv("CLEANER_APP_TOKEN", "")
    descriptor = open_uart(args.device, args.baud)
    try:
        client = CleanerAiClient(args.api_base, token)
        UartBridge(descriptor, BridgeProcessor(client)).run()
    finally:
        os.close(descriptor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
