from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any

from .v4l2_capture import BUNDLE_SCHEMA, CAPTURE_SCHEMA, _sha256_file


TARGET_CAPTURE_SCHEMA = "sanitation-target-capture/1"
TARGET_FINGERPRINT_SCHEMA = "sanitation-target-capture-fingerprint/2"
ROLES = ("front_left", "front", "front_right")


def _safe_name(value: str, label: str) -> str:
    result = re.sub(r"[^\w.-]+", "_", value.strip(), flags=re.UNICODE).strip("._-")
    if not result:
        raise ValueError(f"{label} must contain at least one safe character")
    return result


def dataset_fingerprint(frames: list[dict[str, Any]]) -> str:
    """Match the provenance-bound fingerprint used by the training tools."""
    rows = []
    for item in sorted(frames, key=lambda row: str(row["image_id"])):
        rows.append({
            "image_id": str(item["image_id"]),
            "sha256": str(item["sha256"]),
            "capture_group": str(item.get("capture_group", "")),
            "capture_session": str(item.get("capture_session", "")),
            "capture_route": str(item.get("capture_route", "")),
            "camera_id": str(item.get("camera_id", "")),
            "source_video_sha256": str(item.get("source_video_sha256", "")),
            "split": str(item.get("split", "unassigned")),
            "conditions": sorted(str(value) for value in item.get("conditions", [])),
        })
    encoded = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _relative_file(root: Path, value: Any, label: str) -> Path:
    pure = PurePosixPath(str(value))
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"{label} must be a safe relative POSIX path")
    path = (root / Path(*pure.parts)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes capture root") from exc
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    return path


def _load_capture(capture_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report_path = capture_root / "capture_report.json"
    if not report_path.is_file():
        raise ValueError("capture_report.json is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != CAPTURE_SCHEMA or report.get("status") != "completed":
        raise ValueError("capture report is not a completed supported capture")
    false_claims = (
        "intrinsics_qualified", "extrinsics_qualified", "localization_qualified",
        "map_write_allowed", "motion_authorized",
    )
    if report.get("capture_data_only") is not True or any(
        report.get(name) is not False for name in false_claims
    ):
        raise ValueError("capture report contains unsupported qualification or authorization")
    if tuple(report.get("roles", ())) != ROLES:
        raise ValueError("capture report roles are not the fixed three-camera order")

    rig_record = report.get("rig_preset_snapshot")
    manifest_record = report.get("bundle_manifest")
    if not isinstance(rig_record, dict) or not isinstance(manifest_record, dict):
        raise ValueError("capture report lacks hash-bound rig or bundle manifest")
    rig_path = _relative_file(capture_root, rig_record.get("path"), "rig preset snapshot")
    manifest_path = _relative_file(capture_root, manifest_record.get("path"), "bundle manifest")
    for record, path, label in (
        (rig_record, rig_path, "rig preset snapshot"),
        (manifest_record, manifest_path, "bundle manifest"),
    ):
        if record.get("bytes") != path.stat().st_size or record.get("sha256") != _sha256_file(path):
            raise ValueError(f"{label} hash or byte count differs from capture report")

    channels = report.get("channels")
    if not isinstance(channels, list) or len(channels) != 3:
        raise ValueError("capture report requires three channel records")
    channel_by_role: dict[str, dict[str, Any]] = {}
    for channel in channels:
        if not isinstance(channel, dict) or set(channel) != {
            "role", "channel_id", "part_number", "capture_node", "native_stream",
        }:
            raise ValueError("capture channel record fields are invalid")
        role = str(channel["role"])
        if role not in ROLES or role in channel_by_role:
            raise ValueError("capture channel roles must be unique and known")
        native = channel["native_stream"]
        if not isinstance(native, dict) or set(native) != {"width", "height", "fps", "pixel_format"}:
            raise ValueError("capture native stream fields are invalid")
        if (
            not isinstance(native["width"], int) or isinstance(native["width"], bool)
            or not isinstance(native["height"], int) or isinstance(native["height"], bool)
            or native["width"] <= 0 or native["height"] <= 0
        ):
            raise ValueError("capture native dimensions must be positive integers")
        channel_by_role[role] = channel

    rows: list[dict[str, Any]] = []
    previous_bundle = -1
    previous_time = {role: -1 for role in ROLES}
    previous_sequence = {role: -1 for role in ROLES}
    seen_image_hashes: set[str] = set()
    maximum_skew = report.get("maximum_pairing_skew_ms")
    if not isinstance(maximum_skew, (int, float)) or isinstance(maximum_skew, bool) or maximum_skew <= 0:
        raise ValueError("capture report has no valid maximum pairing skew")
    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid bundle JSON at line {line_number}") from exc
            if not isinstance(row, dict) or row.get("schema") != BUNDLE_SCHEMA:
                raise ValueError(f"unsupported bundle at line {line_number}")
            bundle_sequence = row.get("bundle_sequence")
            if bundle_sequence != previous_bundle + 1:
                raise ValueError("bundle sequence must be contiguous from zero")
            previous_bundle = bundle_sequence
            if row.get("localization_qualified") is not False or row.get("map_write_allowed") is not False or row.get("motion_authorized") is not False:
                raise ValueError("bundle contains forbidden qualification or authorization")
            frame_records = row.get("frames")
            if not isinstance(frame_records, dict) or set(frame_records) != set(ROLES):
                raise ValueError("bundle must contain exactly the fixed three roles")
            for role in ROLES:
                frame = frame_records[role]
                if not isinstance(frame, dict) or set(frame) != {
                    "channel_id", "camera_sequence", "capture_monotonic_ns",
                    "image", "bytes", "sha256",
                }:
                    raise ValueError("bundle frame fields are invalid")
                if frame["channel_id"] != channel_by_role[role]["channel_id"]:
                    raise ValueError("bundle channel identity differs from capture report")
                timestamp = frame["capture_monotonic_ns"]
                if not isinstance(timestamp, int) or isinstance(timestamp, bool) or timestamp <= previous_time[role]:
                    raise ValueError("per-role capture timestamps must increase strictly")
                previous_time[role] = timestamp
                camera_sequence = frame["camera_sequence"]
                if (
                    not isinstance(camera_sequence, int) or isinstance(camera_sequence, bool)
                    or camera_sequence <= previous_sequence[role]
                ):
                    raise ValueError("per-role camera sequences must increase strictly")
                previous_sequence[role] = camera_sequence
                image = _relative_file(capture_root, frame["image"], "captured image")
                if frame["bytes"] != image.stat().st_size or frame["sha256"] != _sha256_file(image):
                    raise ValueError("captured image hash or byte count differs from bundle")
                if frame["sha256"] in seen_image_hashes:
                    raise ValueError("duplicate captured image content would inflate dataset support")
                seen_image_hashes.add(frame["sha256"])
            timestamps = [frame_records[role]["capture_monotonic_ns"] for role in ROLES]
            actual_earliest = min(timestamps)
            actual_latest = max(timestamps)
            actual_skew = (actual_latest - actual_earliest) / 1_000_000.0
            if (
                row.get("earliest_capture_monotonic_ns") != actual_earliest
                or row.get("latest_capture_monotonic_ns") != actual_latest
                or not isinstance(row.get("pairing_skew_ms"), (int, float))
                or isinstance(row.get("pairing_skew_ms"), bool)
                or abs(float(row["pairing_skew_ms"]) - actual_skew) > 1e-9
                or actual_skew > float(maximum_skew)
            ):
                raise ValueError("bundle timestamp envelope or pairing skew is inconsistent")
            rows.append(row)
    if len(rows) != report.get("bundles") or len(rows) != manifest_record.get("records"):
        raise ValueError("bundle counts differ between report and manifest")
    if not rows:
        raise ValueError("completed capture contains no bundles")
    return report, rows


def finalize_target_capture(
    capture: str | Path,
    *,
    session: str,
    route: str,
    conditions: list[str],
) -> dict[str, Any]:
    root = Path(capture).resolve()
    if not root.is_dir():
        raise ValueError("capture root is not a directory")
    destination = root / "dataset_manifest.json"
    frames_destination = root / "frames.jsonl"
    temporaries = (root / "dataset_manifest.json.tmp", root / "frames.jsonl.tmp")
    if destination.exists() or frames_destination.exists() or any(path.exists() for path in temporaries):
        raise FileExistsError("target capture manifest or temporary output already exists")
    safe_session = _safe_name(session, "session")
    safe_route = _safe_name(route, "route")
    normalized_conditions = sorted({str(value).strip() for value in conditions if str(value).strip()})
    if not normalized_conditions:
        raise ValueError("at least one explicit capture condition is required")
    if any(any(ord(character) < 32 for character in value) for value in normalized_conditions):
        raise ValueError("capture conditions must not contain control characters")

    report, bundles = _load_capture(root)
    rig_id = _safe_name(str(report["rig_id"]), "rig_id")
    source_hash = str(report["bundle_manifest"]["sha256"])
    group = _safe_name(
        f"{safe_session}__{safe_route}__{rig_id}__{source_hash[:12]}", "capture_group",
    )
    channels = {str(item["role"]): item for item in report["channels"]}
    first_timestamp = min(
        frame["capture_monotonic_ns"]
        for frame in bundles[0]["frames"].values()
    )
    frames: list[dict[str, Any]] = []
    for bundle in bundles:
        for role in ROLES:
            source = bundle["frames"][role]
            channel = channels[role]
            native = channel["native_stream"]
            image_id = hashlib.sha256(
                f"{source_hash}:{bundle['bundle_sequence']}:{role}:{source['sha256']}".encode()
            ).hexdigest()[:20]
            frames.append({
                "image_id": image_id,
                "image": source["image"],
                "capture_group": group,
                "capture_session": safe_session,
                "capture_route": safe_route,
                "camera_id": rig_id,
                "physical_camera_role": role,
                "channel_id": source["channel_id"],
                "part_number": channel["part_number"],
                "source_video_sha256": source_hash,
                "split": "unassigned",
                "conditions": normalized_conditions,
                "width": native["width"],
                "height": native["height"],
                "frame_index": bundle["bundle_sequence"],
                "timestamp_s": (source["capture_monotonic_ns"] - first_timestamp) / 1_000_000_000.0,
                "capture_monotonic_ns": source["capture_monotonic_ns"],
                "pairing_skew_ms": bundle["pairing_skew_ms"],
                "sha256": source["sha256"],
            })
    fingerprint = dataset_fingerprint(frames)
    if report.get("timestamp_source") == "vin_hardware":
        timestamp_warning = (
            "VIN hardware timestamps establish the recorded common capture clock; "
            "hardware FSYNC is qualified only when the capture report explicitly verifies it."
        )
    else:
        timestamp_warning = (
            "Software read-completion timestamps are not hardware synchronization evidence."
        )
    payload = {
        "schema": TARGET_CAPTURE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_kind": "synchronized_three_camera_target_capture",
        "capture": {
            "session": safe_session,
            "route": safe_route,
            "camera_id": rig_id,
            "camera_roles": list(ROLES),
            "conditions": normalized_conditions,
        },
        "split_policy": {
            "name": "unassigned",
            "invariant": "the complete synchronized three-camera recording is one capture_group",
        },
        "dataset_fingerprint_sha256": fingerprint,
        "dataset_fingerprint_schema": TARGET_FINGERPRINT_SCHEMA,
        "source_capture": {
            "capture_report_sha256": _sha256_file(root / "capture_report.json"),
            "bundle_manifest_sha256": source_hash,
            "rig_preset_sha256": report["rig_preset_snapshot"]["sha256"],
            "bundles": len(bundles),
        },
        "videos": [{
            "capture_group": group,
            "capture_session": safe_session,
            "capture_route": safe_route,
            "camera_id": rig_id,
            "source_sha256": source_hash,
            "split": "unassigned",
            "selected_count": len(frames),
        }],
        "frames": frames,
        "warnings": [
            "Assign the whole capture_group to exactly one split before annotation or training.",
            "Never preannotate, train, tune thresholds or run active learning on a frozen test group.",
            timestamp_warning,
            "This dataset manifest does not qualify localization, map writes or vehicle motion.",
        ],
    }
    frame_lines = "".join(
        json.dumps(frame, ensure_ascii=False, sort_keys=True) + "\n" for frame in frames
    )
    manifest_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    frames_bytes = frame_lines.encode("utf-8")
    manifest_tmp, frames_tmp = temporaries
    committed_frames = False
    try:
        manifest_tmp.write_bytes(manifest_bytes)
        frames_tmp.write_bytes(frames_bytes)
        os.replace(frames_tmp, frames_destination)
        committed_frames = True
        os.replace(manifest_tmp, destination)
    except Exception:
        manifest_tmp.unlink(missing_ok=True)
        frames_tmp.unlink(missing_ok=True)
        if committed_frames and not destination.exists():
            frames_destination.unlink(missing_ok=True)
        raise
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a synchronized capture and publish a group-atomic target dataset manifest"
    )
    parser.add_argument("--capture", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--conditions", required=True, help="comma-separated observed conditions")
    args = parser.parse_args()
    conditions = [item.strip() for item in args.conditions.split(",") if item.strip()]
    payload = finalize_target_capture(
        args.capture, session=args.session, route=args.route, conditions=conditions,
    )
    print(json.dumps({
        "capture": str(Path(args.capture).resolve()),
        "frames": len(payload["frames"]),
        "capture_group": payload["videos"][0]["capture_group"],
        "dataset_fingerprint_sha256": payload["dataset_fingerprint_sha256"],
        "split": "unassigned",
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
