from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable, Mapping, Protocol

from .camera_rig import CameraChannelPreset, CameraRigPreset


CAPTURE_SCHEMA = "cleaner.three-camera-capture/1.0"
BUNDLE_SCHEMA = "cleaner.three-camera-frame-bundle/1.0"


@dataclass(frozen=True)
class FramePacket:
    role: str
    channel_id: str
    sequence: int
    capture_monotonic_ns: int
    frame: Any

    def __post_init__(self) -> None:
        if not self.role or not self.channel_id:
            raise ValueError("frame role and channel_id must be non-empty")
        if (
            not isinstance(self.sequence, int)
            or isinstance(self.sequence, bool)
            or self.sequence < 0
        ):
            raise ValueError("frame sequence must be a nonnegative integer")
        if (
            not isinstance(self.capture_monotonic_ns, int)
            or isinstance(self.capture_monotonic_ns, bool)
            or self.capture_monotonic_ns < 0
        ):
            raise ValueError("capture timestamp must be a nonnegative integer")


@dataclass(frozen=True)
class FrameBundle:
    sequence: int
    frames: Mapping[str, FramePacket]
    earliest_capture_monotonic_ns: int
    latest_capture_monotonic_ns: int
    pairing_skew_ms: float


class SynchronizedFrameBundler:
    """Chronologically pair bounded per-camera queues without blocking producers."""

    def __init__(
        self,
        roles: tuple[str, ...],
        *,
        maximum_pairing_skew_ms: float,
        queue_capacity: int = 4,
    ) -> None:
        if len(roles) != 3 or len(set(roles)) != 3 or any(not role for role in roles):
            raise ValueError("bundler requires three unique camera roles")
        if (
            isinstance(maximum_pairing_skew_ms, bool)
            or not isinstance(maximum_pairing_skew_ms, (int, float))
            or not math.isfinite(float(maximum_pairing_skew_ms))
            or maximum_pairing_skew_ms <= 0.0
        ):
            raise ValueError("maximum pairing skew must be positive and finite")
        if not isinstance(queue_capacity, int) or isinstance(queue_capacity, bool) or queue_capacity < 1:
            raise ValueError("queue capacity must be a positive integer")
        self.roles = roles
        self.maximum_pairing_skew_ns = int(maximum_pairing_skew_ms * 1_000_000)
        self._queues = {role: deque(maxlen=queue_capacity) for role in roles}
        self._last_sequence = {role: -1 for role in roles}
        self._last_timestamp = {role: -1 for role in roles}
        self._bundle_sequence = 0
        self.dropped_overflow = {role: 0 for role in roles}
        self.dropped_skew = {role: 0 for role in roles}
        self._lock = threading.Lock()
        self.condition = threading.Condition(self._lock)

    def push(self, packet: FramePacket) -> None:
        with self.condition:
            if packet.role not in self._queues:
                raise ValueError(f"unexpected camera role: {packet.role}")
            if packet.sequence <= self._last_sequence[packet.role]:
                raise ValueError("camera sequence must increase strictly per role")
            if packet.capture_monotonic_ns <= self._last_timestamp[packet.role]:
                raise ValueError("capture timestamp must increase strictly per role")
            queue = self._queues[packet.role]
            if len(queue) == queue.maxlen:
                self.dropped_overflow[packet.role] += 1
            queue.append(packet)
            self._last_sequence[packet.role] = packet.sequence
            self._last_timestamp[packet.role] = packet.capture_monotonic_ns
            self.condition.notify_all()

    def _pop_ready_locked(self) -> FrameBundle | None:
        while all(self._queues[role] for role in self.roles):
            heads = {role: self._queues[role][0] for role in self.roles}
            timestamps = {
                role: packet.capture_monotonic_ns for role, packet in heads.items()
            }
            earliest = min(timestamps.values())
            latest = max(timestamps.values())
            if latest - earliest <= self.maximum_pairing_skew_ns:
                frames = {role: self._queues[role].popleft() for role in self.roles}
                bundle = FrameBundle(
                    sequence=self._bundle_sequence,
                    frames=frames,
                    earliest_capture_monotonic_ns=earliest,
                    latest_capture_monotonic_ns=latest,
                    pairing_skew_ms=(latest - earliest) / 1_000_000.0,
                )
                self._bundle_sequence += 1
                return bundle
            for role, timestamp in timestamps.items():
                if timestamp == earliest:
                    self._queues[role].popleft()
                    self.dropped_skew[role] += 1
        return None

    def pop_ready(self) -> FrameBundle | None:
        with self._lock:
            return self._pop_ready_locked()

    def wait_ready(self, timeout_s: float) -> FrameBundle | None:
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise ValueError("timeout must be nonnegative and finite")
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while True:
                ready = self._pop_ready_locked()
                if ready is not None:
                    return ready
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self.condition.wait(remaining)


class CaptureDevice(Protocol):
    def read(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


def _opencv_capture(channel: CameraChannelPreset) -> CaptureDevice:
    import cv2

    assert channel.capture_node is not None
    assert channel.native_stream.width is not None
    assert channel.native_stream.height is not None
    assert channel.native_stream.fps is not None
    assert channel.native_stream.pixel_format is not None
    capture = cv2.VideoCapture(channel.capture_node, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"cannot open V4L2 node {channel.capture_node}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, channel.native_stream.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, channel.native_stream.height)
    capture.set(cv2.CAP_PROP_FPS, channel.native_stream.fps)
    capture.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*channel.native_stream.pixel_format),
    )
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def _encode_jpeg(frame: Any, quality: int) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("OpenCV failed to encode captured frame")
    return bytes(encoded)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ThreeCameraDatasetRecorder:
    """Record synchronized JPEG bundles with an append-only audit manifest.

    The recorder is for target-domain data collection only.  Its report always
    keeps localization, map and motion qualification false.
    """

    def __init__(
        self,
        rig: CameraRigPreset,
        output: str | Path,
        *,
        capture_factory: Callable[[CameraChannelPreset], CaptureDevice] = _opencv_capture,
        jpeg_encoder: Callable[[Any, int], bytes] = _encode_jpeg,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        jpeg_quality: int = 95,
        reconnect_backoff_s: float = 0.5,
        queue_capacity: int = 4,
    ) -> None:
        rig.require_capture_ready()
        source_rig = CameraRigPreset.from_file(rig.source_path)
        if source_rig != rig:
            raise RuntimeError("camera rig preset changed after it was loaded")
        self._rig_source_bytes = rig.source_path.read_bytes()
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg quality must be in [1, 100]")
        if not math.isfinite(reconnect_backoff_s) or reconnect_backoff_s <= 0.0:
            raise ValueError("reconnect backoff must be positive and finite")
        self.rig = rig
        self.output = Path(output).resolve()
        self.capture_factory = capture_factory
        self.jpeg_encoder = jpeg_encoder
        self.clock_ns = clock_ns
        self.jpeg_quality = jpeg_quality
        self.reconnect_backoff_s = reconnect_backoff_s
        assert rig.maximum_pairing_skew_ms is not None
        self.bundler = SynchronizedFrameBundler(
            rig.desired_roles,
            maximum_pairing_skew_ms=rig.maximum_pairing_skew_ms,
            queue_capacity=queue_capacity,
        )
        self.stop = threading.Event()
        self.worker_errors: dict[str, str] = {}
        self.reconnects = {role: 0 for role in rig.desired_roles}
        self.frames_read = {role: 0 for role in rig.desired_roles}
        self._metrics_lock = threading.Lock()

    def _worker(self, channel: CameraChannelPreset) -> None:
        role = channel.assigned_role
        assert channel.native_stream.width is not None
        assert channel.native_stream.height is not None
        sequence = 0
        while not self.stop.is_set():
            device: CaptureDevice | None = None
            try:
                device = self.capture_factory(channel)
                while not self.stop.is_set():
                    ok, frame = device.read()
                    timestamp = self.clock_ns()
                    if not ok or frame is None:
                        raise RuntimeError("capture read failed")
                    shape = getattr(frame, "shape", None)
                    if (
                        not isinstance(shape, tuple)
                        or len(shape) < 2
                        or int(shape[1]) != channel.native_stream.width
                        or int(shape[0]) != channel.native_stream.height
                    ):
                        raise RuntimeError(
                            "captured frame dimensions do not match the qualified native stream"
                        )
                    self.bundler.push(FramePacket(
                        role=role,
                        channel_id=channel.channel_id,
                        sequence=sequence,
                        capture_monotonic_ns=timestamp,
                        frame=frame,
                    ))
                    sequence += 1
                    with self._metrics_lock:
                        self.frames_read[role] += 1
            except Exception as exc:  # camera drivers surface heterogeneous errors
                with self._metrics_lock:
                    self.worker_errors[role] = str(exc)
                    self.reconnects[role] += 1
                self.stop.wait(self.reconnect_backoff_s)
            finally:
                if device is not None:
                    try:
                        device.release()
                    except Exception:
                        pass

    def _write_bundle(self, root: Path, bundle: FrameBundle) -> dict[str, Any]:
        rows: dict[str, Any] = {}
        written: list[Path] = []
        temporaries: list[Path] = []
        try:
            for role in self.rig.desired_roles:
                packet = bundle.frames[role]
                encoded = self.jpeg_encoder(packet.frame, self.jpeg_quality)
                if not isinstance(encoded, bytes) or not encoded:
                    raise RuntimeError("JPEG encoder returned no bytes")
                relative = Path("frames") / role / (
                    f"b{bundle.sequence:09d}__c{packet.sequence:012d}__"
                    f"t{packet.capture_monotonic_ns:020d}.jpg"
                )
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".jpg.tmp")
                temporaries.append(temporary)
                temporary.write_bytes(encoded)
                os.replace(temporary, destination)
                temporaries.remove(temporary)
                written.append(destination)
                rows[role] = {
                    "channel_id": packet.channel_id,
                    "camera_sequence": packet.sequence,
                    "capture_monotonic_ns": packet.capture_monotonic_ns,
                    "image": relative.as_posix(),
                    "bytes": len(encoded),
                    "sha256": _sha256_bytes(encoded),
                }
        except Exception:
            for path in temporaries:
                path.unlink(missing_ok=True)
            for path in written:
                path.unlink(missing_ok=True)
            raise
        return {
            "schema": BUNDLE_SCHEMA,
            "bundle_sequence": bundle.sequence,
            "earliest_capture_monotonic_ns": bundle.earliest_capture_monotonic_ns,
            "latest_capture_monotonic_ns": bundle.latest_capture_monotonic_ns,
            "pairing_skew_ms": bundle.pairing_skew_ms,
            "frames": rows,
            "localization_qualified": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }

    def run(self, *, maximum_bundles: int, maximum_duration_s: float) -> dict[str, Any]:
        if (
            not isinstance(maximum_bundles, int)
            or isinstance(maximum_bundles, bool)
            or maximum_bundles < 0
        ):
            raise ValueError("maximum bundles must be a nonnegative integer")
        if not math.isfinite(maximum_duration_s) or maximum_duration_s <= 0.0:
            raise ValueError("maximum duration must be positive and finite")
        if maximum_bundles == 0 and maximum_duration_s <= 0.0:
            raise ValueError("capture must have a finite stop condition")
        if self.output.exists() or self.output.with_suffix(self.output.suffix + ".partial").exists():
            raise FileExistsError("capture output or partial output already exists")
        partial = self.output.with_suffix(self.output.suffix + ".partial")
        partial.mkdir(parents=True)
        rig_snapshot_path = partial / "rig_preset.json"
        rig_snapshot_temporary = partial / "rig_preset.json.tmp"
        rig_snapshot_temporary.write_bytes(self._rig_source_bytes)
        os.replace(rig_snapshot_temporary, rig_snapshot_path)
        manifest_path = partial / "bundles.jsonl"
        threads = [
            threading.Thread(target=self._worker, args=(channel,), daemon=True)
            for channel in self.rig.cameras
        ]
        started_ns = self.clock_ns()
        bundles = 0
        try:
            for thread in threads:
                thread.start()
            with manifest_path.open("w", encoding="utf-8", newline="\n") as stream:
                while not self.stop.is_set():
                    elapsed_s = (self.clock_ns() - started_ns) / 1_000_000_000.0
                    if elapsed_s >= maximum_duration_s:
                        break
                    if maximum_bundles and bundles >= maximum_bundles:
                        break
                    bundle = self.bundler.wait_ready(min(0.25, maximum_duration_s - elapsed_s))
                    if bundle is None:
                        continue
                    row = self._write_bundle(partial, bundle)
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    stream.flush()
                    bundles += 1
        finally:
            self.stop.set()
            for thread in threads:
                thread.join(timeout=2.0)
        if bundles == 0:
            failure = {
                "schema": CAPTURE_SCHEMA,
                "status": "failed_no_synchronized_bundles",
                "worker_errors": dict(self.worker_errors),
                "frames_read": dict(self.frames_read),
                "reconnects": dict(self.reconnects),
                "motion_authorized": False,
            }
            (partial / "capture_failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            raise RuntimeError("no synchronized three-camera bundles were captured")
        completed_ns = self.clock_ns()
        manifest_bytes = manifest_path.stat().st_size
        manifest_sha256 = _sha256_file(manifest_path)
        rig_sha256 = _sha256_bytes(self._rig_source_bytes)
        report = {
            "schema": CAPTURE_SCHEMA,
            "status": "completed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "rig_id": self.rig.rig_id,
            "rig_preset_source": str(self.rig.source_path),
            "rig_preset_snapshot": {
                "path": "rig_preset.json",
                "bytes": len(self._rig_source_bytes),
                "sha256": rig_sha256,
            },
            "roles": list(self.rig.desired_roles),
            "channels": [
                {
                    "role": channel.assigned_role,
                    "channel_id": channel.channel_id,
                    "part_number": channel.part_number,
                    "capture_node": channel.capture_node,
                    "native_stream": {
                        "width": channel.native_stream.width,
                        "height": channel.native_stream.height,
                        "fps": channel.native_stream.fps,
                        "pixel_format": channel.native_stream.pixel_format,
                    },
                }
                for channel in self.rig.cameras
            ],
            "bundles": bundles,
            "frames_read": dict(self.frames_read),
            "reconnects": dict(self.reconnects),
            "last_worker_errors": dict(self.worker_errors),
            "dropped_overflow": dict(self.bundler.dropped_overflow),
            "dropped_pairing_skew": dict(self.bundler.dropped_skew),
            "maximum_pairing_skew_ms": self.rig.maximum_pairing_skew_ms,
            "elapsed_s": (completed_ns - started_ns) / 1_000_000_000.0,
            "bundle_manifest": {
                "path": "bundles.jsonl",
                "records": bundles,
                "bytes": manifest_bytes,
                "sha256": manifest_sha256,
            },
            "capture_data_only": True,
            "intrinsics_qualified": False,
            "extrinsics_qualified": False,
            "localization_qualified": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }
        (partial / "capture_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        partial.replace(self.output)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture synchronized, audit-ready target-domain frames from three V4L2 cameras"
    )
    parser.add_argument("--rig", required=True, help="physically verified capture-ready rig JSON")
    parser.add_argument("--output", required=True, help="new output directory; never overwritten")
    parser.add_argument("--bundles", type=int, default=0, help="0 uses duration only")
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--reconnect-backoff-s", type=float, default=0.5)
    parser.add_argument("--queue-capacity", type=int, default=4)
    args = parser.parse_args()
    rig = CameraRigPreset.from_file(args.rig)
    rig.require_capture_ready()
    for channel in rig.cameras:
        assert channel.capture_node is not None
        node = Path(channel.capture_node)
        if not node.exists():
            raise SystemExit(f"configured V4L2 node is absent: {node}")
    recorder = ThreeCameraDatasetRecorder(
        rig,
        args.output,
        jpeg_quality=args.jpeg_quality,
        reconnect_backoff_s=args.reconnect_backoff_s,
        queue_capacity=args.queue_capacity,
    )
    def request_stop(_signum: int, _frame: Any) -> None:
        recorder.stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    # Signal handling is local to the recorder and never touches cleaner-ai or
    # MCU transports.
    report = recorder.run(
        maximum_bundles=args.bundles,
        maximum_duration_s=args.duration_s,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
