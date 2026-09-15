from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import socket
import threading
import time
from typing import Any, Callable, Protocol, Sequence

from .hbn_camera_topology import HbnCameraTopology
from .hbn_frame_ipc import (
    FORBIDDEN_MCU_SOCKET,
    HbnNv12Frame,
    UnixHbnFrameSource,
)
from .hbn_frame_pairing import HbnFrameTripletAssembler, ORDERED_ROLES
from .v4l2_capture import (
    BUNDLE_SCHEMA,
    CAPTURE_SCHEMA,
    _encode_jpeg,
    _sha256_bytes,
    _sha256_file,
)


HBN_DATASET_CAPTURE_SCHEMA = "cleaner.hbn-dataset-capture/1.0"


class HbnSource(Protocol):
    def connect(self) -> None: ...
    def receive(self) -> list[HbnNv12Frame]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class FrameQualityPolicy:
    minimum_laplacian_variance: float = 12.0
    minimum_mean_luma: float = 5.0
    maximum_mean_luma: float = 250.0
    maximum_dark_fraction: float = 0.95
    maximum_bright_fraction: float = 0.95
    minimum_duplicate_mad: float = 0.5

    def __post_init__(self) -> None:
        numeric = (
            self.minimum_laplacian_variance,
            self.minimum_mean_luma,
            self.maximum_mean_luma,
            self.maximum_dark_fraction,
            self.maximum_bright_fraction,
            self.minimum_duplicate_mad,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in numeric
        ):
            raise ValueError("frame quality limits must be finite numbers")
        if self.minimum_laplacian_variance < 0.0:
            raise ValueError("minimum Laplacian variance cannot be negative")
        if not 0.0 <= self.minimum_mean_luma < self.maximum_mean_luma <= 255.0:
            raise ValueError("mean luma interval must be within [0, 255]")
        if not 0.0 <= self.maximum_dark_fraction <= 1.0:
            raise ValueError("maximum dark fraction must be in [0, 1]")
        if not 0.0 <= self.maximum_bright_fraction <= 1.0:
            raise ValueError("maximum bright fraction must be in [0, 1]")
        if self.minimum_duplicate_mad < 0.0:
            raise ValueError("minimum duplicate MAD cannot be negative")

    def to_mapping(self) -> dict[str, float]:
        return {
            "minimum_laplacian_variance": float(self.minimum_laplacian_variance),
            "minimum_mean_luma": float(self.minimum_mean_luma),
            "maximum_mean_luma": float(self.maximum_mean_luma),
            "maximum_dark_fraction": float(self.maximum_dark_fraction),
            "maximum_bright_fraction": float(self.maximum_bright_fraction),
            "minimum_duplicate_mad": float(self.minimum_duplicate_mad),
        }


@dataclass(frozen=True)
class FrameQuality:
    accepted: bool
    reasons: tuple[str, ...]
    mean_luma: float
    dark_fraction: float
    bright_fraction: float
    laplacian_variance: float
    previous_thumbnail_mad: float | None
    thumbnail: Any

    def to_mapping(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "mean_luma": self.mean_luma,
            "dark_fraction": self.dark_fraction,
            "bright_fraction": self.bright_fraction,
            "laplacian_variance": self.laplacian_variance,
            "previous_thumbnail_mad": self.previous_thumbnail_mad,
        }


def assess_frame_quality(
    frame: Any,
    policy: FrameQualityPolicy,
    *,
    previous_thumbnail: Any | None = None,
) -> FrameQuality:
    import numpy as np

    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("quality input must be a uint8 NumPy image")
    if frame.ndim == 3 and frame.shape[2] == 3:
        # Integer BT.601 approximation for BGR input. Keeping this metric in
        # NumPy avoids coupling dataset admission to a particular OpenCV build.
        wide = frame.astype(np.uint16)
        gray = (
            (29 * wide[:, :, 0] + 150 * wide[:, :, 1] + 77 * wide[:, :, 2] + 128)
            >> 8
        ).astype(np.uint8)
    elif frame.ndim == 2:
        gray = frame
    else:
        raise ValueError("quality input must be grayscale or BGR")
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        raise ValueError("quality input is too small")
    mean = float(gray.mean())
    dark = float(np.count_nonzero(gray <= 5) / gray.size)
    bright = float(np.count_nonzero(gray >= 250) / gray.size)
    signed = gray.astype(np.int16)
    laplace = (
        4 * signed[1:-1, 1:-1]
        - signed[:-2, 1:-1]
        - signed[2:, 1:-1]
        - signed[1:-1, :-2]
        - signed[1:-1, 2:]
    )
    laplacian = float(laplace.var())
    y_indices = np.linspace(0, gray.shape[0] - 1, 16).astype(np.intp)
    x_indices = np.linspace(0, gray.shape[1] - 1, 16).astype(np.intp)
    thumbnail = gray[np.ix_(y_indices, x_indices)]
    duplicate_mad: float | None = None
    if previous_thumbnail is not None:
        previous = np.asarray(previous_thumbnail)
        if previous.shape != thumbnail.shape:
            raise ValueError("previous quality thumbnail has an unexpected shape")
        duplicate_mad = float(
            np.abs(thumbnail.astype(np.int16) - previous.astype(np.int16)).mean()
        )
    reasons: list[str] = []
    if laplacian < policy.minimum_laplacian_variance:
        reasons.append("blur")
    if mean < policy.minimum_mean_luma:
        reasons.append("underexposed_mean")
    if mean > policy.maximum_mean_luma:
        reasons.append("overexposed_mean")
    if dark > policy.maximum_dark_fraction:
        reasons.append("underexposed_clipping")
    if bright > policy.maximum_bright_fraction:
        reasons.append("overexposed_clipping")
    if duplicate_mad is not None and duplicate_mad < policy.minimum_duplicate_mad:
        reasons.append("near_duplicate")
    return FrameQuality(
        accepted=not reasons,
        reasons=tuple(reasons),
        mean_luma=mean,
        dark_fraction=dark,
        bright_fraction=bright,
        laplacian_variance=laplacian,
        previous_thumbnail_mad=duplicate_mad,
        thumbnail=thumbnail.copy(),
    )


class HbnThreeCameraDatasetRecorder:
    """Persist capture-qualified HBN triplets as an audit-ready target dataset.

    The native process remains the sole owner of MAX96712/VIN/ISP/PYM. This
    consumer cannot authorize localization, map writes, MCU dispatch or motion.
    """

    def __init__(
        self,
        topology: HbnCameraTopology,
        socket_path: str | Path,
        output: str | Path,
        *,
        source_factory: Callable[[], HbnSource] | None = None,
        frame_decoder: Callable[[HbnNv12Frame], Any] | None = None,
        jpeg_encoder: Callable[[Any, int], bytes] = _encode_jpeg,
        quality_policy: FrameQualityPolicy | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        jpeg_quality: int = 95,
        sampling_hz: float = 2.0,
        reconnect_backoff_s: float = 0.5,
    ) -> None:
        topology.require_three_camera_capture_ready()
        reloaded = HbnCameraTopology.from_files(
            topology.source_path, topology.catalog_path
        )
        if reloaded != topology:
            raise RuntimeError("HBN topology changed after it was loaded")
        socket_value = PurePosixPath(str(socket_path))
        if not socket_value.is_absolute():
            raise ValueError("HBN dataset socket path must be absolute")
        if socket_value == FORBIDDEN_MCU_SOCKET:
            raise ValueError("MCU command socket cannot be used as a dataset source")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("JPEG quality must be in [1, 100]")
        if (
            isinstance(sampling_hz, bool)
            or not isinstance(sampling_hz, (int, float))
            or not math.isfinite(float(sampling_hz))
            or not 0.0 < sampling_hz <= 24.0
        ):
            raise ValueError("sampling_hz must be finite and in (0, 24]")
        if not math.isfinite(reconnect_backoff_s) or reconnect_backoff_s <= 0.0:
            raise ValueError("reconnect backoff must be positive and finite")
        self.topology = topology
        self.socket_path = socket_value
        self.output = Path(output).resolve()
        self.source_factory = source_factory or (
            lambda: UnixHbnFrameSource(self.socket_path, timeout_s=1.0)
        )
        self.frame_decoder = frame_decoder or (
            lambda frame: frame.to_bgr_packet().frame
        )
        self.jpeg_encoder = jpeg_encoder
        self.quality_policy = quality_policy or FrameQualityPolicy()
        self.clock_ns = clock_ns
        self.jpeg_quality = jpeg_quality
        self.sampling_hz = float(sampling_hz)
        self.minimum_sample_interval_ns = int(1_000_000_000 / self.sampling_hz)
        self.reconnect_backoff_s = reconnect_backoff_s
        assert topology.maximum_pairing_skew_ms is not None
        self.assembler = HbnFrameTripletAssembler(
            topology.channel_by_role(),
            maximum_skew_ms=topology.maximum_pairing_skew_ms,
            require_hardware_synchronization=topology.hardware_fsync_verified,
        )
        self.stop = threading.Event()
        self.frames_received = dict.fromkeys(ORDERED_ROLES, 0)
        self.source_connections = 0
        self.source_reconnects = 0
        self.last_source_error: str | None = None
        self.skipped_sampling_interval = 0
        self.rejected_triplets = 0
        self.quality_rejections = {role: {} for role in ORDERED_ROLES}
        self._previous_thumbnails: dict[str, Any] = {}
        self._topology_source_bytes = topology.source_path.read_bytes()
        self._ports_by_role = {
            port.assigned_role: port
            for port in topology.ports
            if port.assigned_role is not None
        }

    def _assess_triplet(
        self, triplet: tuple[HbnNv12Frame, HbnNv12Frame, HbnNv12Frame]
    ) -> tuple[dict[str, Any], dict[str, FrameQuality]]:
        images: dict[str, Any] = {}
        quality: dict[str, FrameQuality] = {}
        for frame in triplet:
            role = frame.header.role
            image = self.frame_decoder(frame)
            port = self._ports_by_role[role]
            shape = getattr(image, "shape", None)
            if (
                not isinstance(shape, tuple)
                or len(shape) != 3
                or shape[2] != 3
                or shape[0] != port.height
                or shape[1] != port.width
            ):
                raise RuntimeError("decoded HBN dimensions differ from qualified topology")
            images[role] = image
            quality[role] = assess_frame_quality(
                image,
                self.quality_policy,
                previous_thumbnail=self._previous_thumbnails.get(role),
            )
        return images, quality

    def _record_rejection(self, quality: dict[str, FrameQuality]) -> None:
        self.rejected_triplets += 1
        for role, result in quality.items():
            for reason in result.reasons:
                counters = self.quality_rejections[role]
                counters[reason] = counters.get(reason, 0) + 1

    def _write_triplet(
        self,
        root: Path,
        bundle_sequence: int,
        triplet: tuple[HbnNv12Frame, HbnNv12Frame, HbnNv12Frame],
        images: dict[str, Any],
        quality: dict[str, FrameQuality],
    ) -> dict[str, Any]:
        frames_by_role = {frame.header.role: frame for frame in triplet}
        timestamps = [frame.header.capture_monotonic_ns for frame in triplet]
        earliest = min(timestamps)
        latest = max(timestamps)
        rows: dict[str, Any] = {}
        written: list[Path] = []
        temporaries: list[Path] = []
        try:
            for role in ORDERED_ROLES:
                frame = frames_by_role[role]
                encoded = self.jpeg_encoder(images[role], self.jpeg_quality)
                if not isinstance(encoded, bytes) or not encoded:
                    raise RuntimeError("JPEG encoder returned no bytes")
                relative = Path("frames") / role / (
                    f"b{bundle_sequence:09d}__c{frame.header.sequence:012d}__"
                    f"t{frame.header.capture_monotonic_ns:020d}.jpg"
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
                    "channel_id": frame.header.channel_id,
                    "camera_sequence": frame.header.sequence,
                    "capture_monotonic_ns": frame.header.capture_monotonic_ns,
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
            "bundle_sequence": bundle_sequence,
            "earliest_capture_monotonic_ns": earliest,
            "latest_capture_monotonic_ns": latest,
            "pairing_skew_ms": (latest - earliest) / 1_000_000.0,
            "frames": rows,
            "quality": {
                "schema": "cleaner.frame-quality/1.0",
                "triplet_accepted": True,
                "per_role": {
                    role: quality[role].to_mapping() for role in ORDERED_ROLES
                },
            },
            "localization_qualified": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }

    def _close_source(self, source: HbnSource | None) -> None:
        if source is not None:
            try:
                source.close()
            except Exception:
                pass

    def run(self, *, maximum_bundles: int, maximum_duration_s: float) -> dict[str, Any]:
        if (
            not isinstance(maximum_bundles, int)
            or isinstance(maximum_bundles, bool)
            or maximum_bundles < 0
        ):
            raise ValueError("maximum bundles must be a nonnegative integer")
        if (
            isinstance(maximum_duration_s, bool)
            or not isinstance(maximum_duration_s, (int, float))
            or not math.isfinite(float(maximum_duration_s))
            or maximum_duration_s <= 0.0
        ):
            raise ValueError("maximum duration must be positive and finite")
        partial = self.output.with_suffix(self.output.suffix + ".partial")
        if self.output.exists() or partial.exists():
            raise FileExistsError("capture output or partial output already exists")
        partial.mkdir(parents=True)
        topology_snapshot = partial / "hbn_topology.json"
        topology_tmp = partial / "hbn_topology.json.tmp"
        topology_tmp.write_bytes(self._topology_source_bytes)
        os.replace(topology_tmp, topology_snapshot)
        manifest_path = partial / "bundles.jsonl"
        started_ns = self.clock_ns()
        accepted = 0
        last_saved_timestamp: int | None = None
        source: HbnSource | None = None
        first_connection = True
        try:
            with manifest_path.open("w", encoding="utf-8", newline="\n") as manifest:
                while not self.stop.is_set():
                    elapsed_s = (self.clock_ns() - started_ns) / 1_000_000_000.0
                    if elapsed_s >= maximum_duration_s:
                        break
                    if maximum_bundles and accepted >= maximum_bundles:
                        break
                    if source is None:
                        try:
                            source = self.source_factory()
                            source.connect()
                            self.source_connections += 1
                            if not first_connection:
                                self.source_reconnects += 1
                            first_connection = False
                        except OSError as exc:
                            self.last_source_error = f"{type(exc).__name__}: {exc}"
                            self._close_source(source)
                            source = None
                            self.stop.wait(self.reconnect_backoff_s)
                            continue
                    try:
                        received = source.receive()
                    except (EOFError, TimeoutError, socket.timeout, OSError) as exc:
                        self.last_source_error = f"{type(exc).__name__}: {exc}"
                        self.assembler.discard_pending_on_source_reset()
                        remembered = source
                        source = None
                        self._close_source(remembered)
                        self.stop.wait(self.reconnect_backoff_s)
                        continue
                    for frame in received:
                        self.frames_received[frame.header.role] += 1
                    for triplet in self.assembler.ingest(received):
                        latest = max(
                            frame.header.capture_monotonic_ns for frame in triplet
                        )
                        if (
                            last_saved_timestamp is not None
                            and latest - last_saved_timestamp < self.minimum_sample_interval_ns
                        ):
                            self.skipped_sampling_interval += 1
                            continue
                        images, quality = self._assess_triplet(triplet)
                        if not all(result.accepted for result in quality.values()):
                            self._record_rejection(quality)
                            continue
                        row = self._write_triplet(
                            partial, accepted, triplet, images, quality
                        )
                        manifest.write(
                            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                        )
                        manifest.flush()
                        for role in ORDERED_ROLES:
                            self._previous_thumbnails[role] = quality[role].thumbnail
                        last_saved_timestamp = latest
                        accepted += 1
                        if maximum_bundles and accepted >= maximum_bundles:
                            break
        finally:
            self.stop.set()
            self._close_source(source)
        if accepted == 0:
            failure = {
                "schema": HBN_DATASET_CAPTURE_SCHEMA,
                "status": "failed_no_accepted_triplets",
                "frames_received": dict(self.frames_received),
                "source_connections": self.source_connections,
                "source_reconnects": self.source_reconnects,
                "last_source_error": self.last_source_error,
                "pairing": self.assembler.report(),
                "rejected_triplets": self.rejected_triplets,
                "quality_rejections": self.quality_rejections,
                "capture_data_only": True,
                "map_write_allowed": False,
                "motion_authorized": False,
            }
            (partial / "capture_failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            raise RuntimeError("no quality-qualified HBN triplets were captured")
        completed_ns = self.clock_ns()
        manifest_record = {
            "path": "bundles.jsonl",
            "records": accepted,
            "bytes": manifest_path.stat().st_size,
            "sha256": _sha256_file(manifest_path),
        }
        report = {
            "schema": CAPTURE_SCHEMA,
            "status": "completed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture_backend": "hbn_unix_nv12",
            "capture_backend_schema": HBN_DATASET_CAPTURE_SCHEMA,
            "rig_id": self.topology.topology_id,
            "rig_preset_source": str(self.topology.source_path),
            "rig_preset_snapshot": {
                "path": "hbn_topology.json",
                "bytes": len(self._topology_source_bytes),
                "sha256": _sha256_bytes(self._topology_source_bytes),
            },
            "roles": list(ORDERED_ROLES),
            "channels": [
                {
                    "role": role,
                    "channel_id": self.topology.channel_by_role()[role],
                    "part_number": self._ports_by_role[role].part_number,
                    "capture_node": f"hbn-unix:{self.socket_path}",
                    "native_stream": {
                        "width": self._ports_by_role[role].width,
                        "height": self._ports_by_role[role].height,
                        "fps": self._ports_by_role[role].fps,
                        "pixel_format": "NV12",
                    },
                }
                for role in ORDERED_ROLES
            ],
            "timestamp_source": "vin_hardware",
            "hardware_synchronized": self.topology.hardware_fsync_verified,
            "bundles": accepted,
            "frames_read": dict(self.frames_received),
            "reconnects": {"hbn_socket": self.source_reconnects},
            "last_worker_errors": (
                {} if self.last_source_error is None else {"hbn_socket": self.last_source_error}
            ),
            "dropped_overflow": dict(self.assembler.report()["replaced_pending"]),
            "dropped_pairing_skew": dict(self.assembler.report()["skew_dropped"]),
            "maximum_pairing_skew_ms": self.topology.maximum_pairing_skew_ms,
            "pairing_report": self.assembler.report(),
            "sampling_hz": self.sampling_hz,
            "skipped_sampling_interval": self.skipped_sampling_interval,
            "quality_policy": self.quality_policy.to_mapping(),
            "rejected_triplets": self.rejected_triplets,
            "quality_rejections": self.quality_rejections,
            "elapsed_s": (completed_ns - started_ns) / 1_000_000_000.0,
            "bundle_manifest": manifest_record,
            "capture_data_only": True,
            "intrinsics_qualified": False,
            "extrinsics_qualified": False,
            "localization_qualified": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }
        (partial / "capture_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        partial.replace(self.output)
        return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Capture hash-bound, quality-filtered target data from a qualified "
            "three-camera HBN NV12 producer"
        )
    )
    parser.add_argument("--topology", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bundles", type=int, default=0)
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--sampling-hz", type=float, default=2.0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--reconnect-backoff-s", type=float, default=0.5)
    parser.add_argument("--minimum-laplacian-variance", type=float, default=12.0)
    parser.add_argument("--minimum-mean-luma", type=float, default=5.0)
    parser.add_argument("--maximum-mean-luma", type=float, default=250.0)
    parser.add_argument("--maximum-dark-fraction", type=float, default=0.95)
    parser.add_argument("--maximum-bright-fraction", type=float, default=0.95)
    parser.add_argument("--minimum-duplicate-mad", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        topology = HbnCameraTopology.from_files(args.topology, args.catalog)
        recorder = HbnThreeCameraDatasetRecorder(
            topology,
            args.socket,
            args.output,
            jpeg_quality=args.jpeg_quality,
            sampling_hz=args.sampling_hz,
            reconnect_backoff_s=args.reconnect_backoff_s,
            quality_policy=FrameQualityPolicy(
                minimum_laplacian_variance=args.minimum_laplacian_variance,
                minimum_mean_luma=args.minimum_mean_luma,
                maximum_mean_luma=args.maximum_mean_luma,
                maximum_dark_fraction=args.maximum_dark_fraction,
                maximum_bright_fraction=args.maximum_bright_fraction,
                minimum_duplicate_mad=args.minimum_duplicate_mad,
            ),
        )

        def request_stop(_signum: int, _frame: Any) -> None:
            recorder.stop.set()

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        report = recorder.run(
            maximum_bundles=args.bundles,
            maximum_duration_s=args.duration_s,
        )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "schema": "cleaner.hbn-dataset-capture-result/1.0",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "map_write_allowed": False,
            "motion_authorized": False,
        }, ensure_ascii=False, sort_keys=True))
        return 2
    print(json.dumps({
        "schema": "cleaner.hbn-dataset-capture-result/1.0",
        "status": "completed",
        "output": str(Path(args.output).resolve()),
        "bundles": report["bundles"],
        "rejected_triplets": report["rejected_triplets"],
        "map_write_allowed": False,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
