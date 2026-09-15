from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from .hbn_camera_topology import HbnCameraTopology


CAPTURE_MANIFEST_SCHEMA = "cleaner.hbn-capture-manifest/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_capture_manifest(topology: HbnCameraTopology) -> dict[str, Any]:
    topology.require_camera_capture_ready()
    channels = topology.channel_by_role()
    active = sorted(
        (port for port in topology.ports if port.assigned_role is not None),
        key=lambda port: (port.link_port, port.port),
    )
    return {
        "schema": CAPTURE_MANIFEST_SCHEMA,
        "topology": {
            "id": topology.topology_id,
            "path": str(topology.source_path),
            "sha256": _sha256(topology.source_path),
            "catalog_path": str(topology.catalog_path),
            "catalog_sha256": topology.catalog_sha256,
        },
        "normalization_owner": (
            "one native process owns MAX96712, camera nodes, VIN/ISP/VSE and "
            "emits NV12 only"
        ),
        "channels": [
            {
                "port": port.port,
                "channel_id": channels[port.assigned_role],
                "role": port.assigned_role,
                "part_number": port.part_number,
                "sensor_plugin": port.sensor_plugin,
                "extra_mode": port.extra_mode,
                "mode_name": port.mode_name,
                "link_port": port.link_port,
                "virtual_channel": port.virtual_channel,
                "native_input_format": port.native_input_format,
                "normalized_output_format": port.normalized_output_format,
                "width": port.width,
                "height": port.height,
                "fps": port.fps,
            }
            for port in active
        ],
        "synchronization": {
            "timestamp_source": topology.timestamp_source,
            "hardware_synchronized": topology.hardware_fsync_verified,
            "maximum_pairing_skew_ms": topology.maximum_pairing_skew_ms,
        },
        "frame_protocol": "cleaner.hbn-nv12-frame/1.0",
        "map_write_allowed": False,
        "motion_authorized": False,
    }


def write_capture_manifest(payload: dict[str, Any], output: str | Path) -> Path:
    destination = Path(output).resolve()
    if not destination.parent.is_dir():
        raise FileNotFoundError("capture manifest parent directory does not exist")
    data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            destination.unlink()
        except FileNotFoundError:
            pass
        raise
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cleaner-vision-hbn-capture-manifest",
        description="Generate native HBN inputs only from a capture-qualified topology",
    )
    parser.add_argument("--topology", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        topology = HbnCameraTopology.from_files(args.topology, args.catalog)
        payload = build_capture_manifest(topology)
        destination = write_capture_manifest(payload, args.output)
        report = {
            "schema": "cleaner.hbn-capture-manifest-result/1.0",
            "written": True,
            "output": str(destination),
            "sha256": _sha256(destination),
            "channels": len(payload["channels"]),
            "map_write_allowed": False,
            "motion_authorized": False,
        }
        code = 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        report = {
            "schema": "cleaner.hbn-capture-manifest-result/1.0",
            "written": False,
            "error": f"{type(exc).__name__}: {exc}",
            "map_write_allowed": False,
            "motion_authorized": False,
        }
        code = 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
