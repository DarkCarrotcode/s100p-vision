from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .hbn_camera_topology import (
    HbnCameraTopology,
    MAXIMUM_CAPTURE_PAIRING_SKEW_MS,
    PORTS,
)


PREFLIGHT_SCHEMA = "cleaner.hbn-camera-preflight/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_failures(topology: HbnCameraTopology) -> list[str]:
    failures: list[str] = []
    active = tuple(port for port in topology.ports if port.connection_status != "empty")
    if len(active) not in {3, 4}:
        failures.append(f"expected exactly 3 or 4 non-empty ports, found {len(active)}")
    for port in active:
        if not port.capture_ready:
            failures.append(f"{port.port} is not verified for stable capture")
    roles = {port.assigned_role for port in active if port.assigned_role is not None}
    expected_roles = (
        {"front_left", "front", "front_right", "rear"}
        if len(active) == 4
        else {"front_left", "front", "front_right"}
    )
    if roles != expected_roles:
        failures.append("active front_left/front/front_right[/rear] role binding is incomplete")
    parts = [port.part_number for port in active]
    if any(value is None for value in parts):
        failures.append("all active part number bindings are required")
    # Identical left/right camera modules legitimately share a part number.
    # Physical link and VC assignments, however, must remain one-to-one.
    for attribute, label in (
        ("link_port", "GMSL link"),
        ("virtual_channel", "virtual channel"),
    ):
        values = [getattr(port, attribute) for port in active]
        if any(value is None for value in values) or len(set(values)) != len(values):
            failures.append(f"all active {label} bindings must be unique")
    if topology.timestamp_source != "vin_hardware":
        failures.append("multi-camera capture requires VIN hardware timestamps")
    if topology.maximum_pairing_skew_ms is None:
        failures.append("multi-camera pairing skew has not been measured")
    elif topology.maximum_pairing_skew_ms > MAXIMUM_CAPTURE_PAIRING_SKEW_MS:
        failures.append(
            "measured multi-camera pairing skew exceeds "
            f"{MAXIMUM_CAPTURE_PAIRING_SKEW_MS:g} ms"
        )
    return failures


def evaluate(
    topology: HbnCameraTopology,
    *,
    check: str,
    port_name: str | None = None,
) -> dict[str, Any]:
    if check not in {"audit", "probe", "capture"}:
        raise ValueError("check must be audit, probe or capture")
    if check == "probe" and port_name not in PORTS:
        raise ValueError("probe check requires one supported --port")
    if check != "probe" and port_name is not None:
        raise ValueError("--port is only valid with --check probe")

    failures: list[str]
    if check == "audit":
        gate_passed = True
        failures = []
    elif check == "probe":
        selected = topology.port(port_name)
        gate_passed = selected.probe_ready
        failures = [] if gate_passed else [
            f"{selected.port} is not verified for an explicit supplier-profile probe"
        ]
    else:
        gate_passed = topology.camera_capture_ready
        failures = [] if gate_passed else _capture_failures(topology)

    return {
        "schema": PREFLIGHT_SCHEMA,
        "check": check,
        "gate_passed": gate_passed,
        "topology_id": topology.topology_id,
        "topology_path": str(topology.source_path),
        "topology_sha256": _sha256(topology.source_path),
        "catalog_path": str(topology.catalog_path),
        "catalog_sha256": topology.catalog_sha256,
        "selected_probe_port": port_name,
        "ports": [
            {
                "port": port.port,
                "connection_status": port.connection_status,
                "part_number": port.part_number,
                "assigned_role": port.assigned_role,
                "sensor_plugin": port.sensor_plugin,
                "extra_mode": port.extra_mode,
                "virtual_channel": port.virtual_channel,
                "probe_ready": port.probe_ready,
                "capture_ready": port.capture_ready,
            }
            for port in topology.ports
        ],
        "synchronization": {
            "timestamp_source": topology.timestamp_source,
            "hardware_fsync_verified": topology.hardware_fsync_verified,
            "maximum_pairing_skew_ms": topology.maximum_pairing_skew_ms,
        },
        "three_camera_capture_ready": topology.three_camera_capture_ready,
        "four_camera_capture_ready": topology.four_camera_capture_ready,
        "camera_capture_ready": topology.camera_capture_ready,
        "failures": failures,
        "live_camera_accessed": False,
        "map_write_allowed": False,
        "motion_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cleaner-vision-hbn-preflight",
        description="Fail-closed audit/gate for a catalog-bound HBN camera topology",
    )
    parser.add_argument("--topology", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--check", choices=("audit", "probe", "capture"), required=True)
    parser.add_argument("--port", choices=PORTS)
    args = parser.parse_args(argv)
    try:
        topology = HbnCameraTopology.from_files(args.topology, args.catalog)
        report = evaluate(topology, check=args.check, port_name=args.port)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        report = {
            "schema": PREFLIGHT_SCHEMA,
            "check": args.check,
            "gate_passed": False,
            "failures": [f"{type(exc).__name__}: {exc}"],
            "live_camera_accessed": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
