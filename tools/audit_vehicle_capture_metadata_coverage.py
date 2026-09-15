from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from tools.prepare_vehicle_video import FINGERPRINT_SCHEMA, dataset_fingerprint, sha256_file


CAPTURE_SCHEMA = "sanitation-target-capture/1"
REPORT_SCHEMA = "sanitation-target-capture-metadata-coverage/1"
REQUIRED_CONDITIONS = ("backlight", "wet", "leaf_pile", "shadow")
CANONICAL_GATES = {
    "minimum_test_frames": 1000,
    "minimum_test_capture_groups": 10,
    "minimum_test_sessions": 3,
    "minimum_test_routes": 3,
    "minimum_condition_frames": 50,
    "minimum_condition_capture_groups": 3,
}


def _nonempty(value: Any, fallback: Any = "") -> str:
    result = str(value if value not in (None, "") else fallback).strip()
    return result


def analyze_capture_metadata(
    capture: dict[str, Any],
    group_splits: dict[str, str],
) -> dict[str, Any]:
    if capture.get("schema") != CAPTURE_SCHEMA:
        raise ValueError("unsupported target capture schema")
    frames = capture.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("capture manifest must contain frames")
    if capture.get("dataset_fingerprint_schema") != FINGERPRINT_SCHEMA:
        raise ValueError("capture manifest must use the current /2 dataset fingerprint")
    if capture.get("dataset_fingerprint_sha256") != dataset_fingerprint(frames):
        raise ValueError("capture dataset fingerprint changed")
    image_ids = [str(frame.get("image_id", "")) for frame in frames]
    if any(not value for value in image_ids) or len(set(image_ids)) != len(image_ids):
        raise ValueError("capture image identities are missing or duplicated")
    groups = {str(frame.get("capture_group", "")) for frame in frames}
    if "" in groups:
        raise ValueError("capture_group is required for every frame")
    if set(group_splits) != groups:
        missing = sorted(groups - set(group_splits))
        extra = sorted(set(group_splits) - groups)
        raise ValueError(f"group split coverage differs from capture groups: missing={missing}, extra={extra}")
    if any(value not in {"train", "val", "test"} for value in group_splits.values()):
        raise ValueError("group split values must be train, val or test")

    capture_defaults = capture.get("capture", {})
    if not isinstance(capture_defaults, dict):
        raise ValueError("capture defaults must be an object")
    global_conditions = capture_defaults.get("conditions", [])
    if not isinstance(global_conditions, list):
        raise ValueError("global conditions must be a list")
    split_frames = Counter()
    split_groups: dict[str, set[str]] = defaultdict(set)
    test_sessions: set[str] = set()
    test_routes: set[str] = set()
    condition_frames = Counter()
    condition_groups: dict[str, set[str]] = defaultdict(set)
    per_group_identity: dict[str, tuple[str, str, str, str]] = {}
    for frame in frames:
        group = str(frame["capture_group"])
        split = group_splits[group]
        embedded = str(frame.get("split", "unassigned"))
        if embedded not in {"unassigned", split}:
            raise ValueError(f"frame split conflicts with group split: {frame['image_id']}")
        session = _nonempty(frame.get("capture_session"), capture_defaults.get("session"))
        route = _nonempty(frame.get("capture_route"), capture_defaults.get("route"))
        camera = _nonempty(frame.get("camera_id"), capture_defaults.get("camera_id"))
        source_video = _nonempty(frame.get("source_video_sha256"))
        identity = (session, route, camera, source_video)
        if any(not value for value in identity):
            raise ValueError(f"incomplete capture provenance for frame {frame['image_id']}")
        previous = per_group_identity.setdefault(group, identity)
        if previous != identity:
            raise ValueError(f"capture provenance changes within group {group}")
        raw_conditions = frame.get("conditions")
        if raw_conditions is None or raw_conditions == []:
            raw_conditions = global_conditions
        if not isinstance(raw_conditions, list):
            raise ValueError(f"frame conditions must be a list: {frame['image_id']}")
        conditions = {str(value).strip() for value in raw_conditions if str(value).strip()}
        split_frames[split] += 1
        split_groups[split].add(group)
        if split == "test":
            test_sessions.add(session)
            test_routes.add(route)
            for condition in conditions:
                condition_frames[condition] += 1
                condition_groups[condition].add(group)

    observed = {
        "split_frames": {name: split_frames[name] for name in ("train", "val", "test")},
        "split_capture_groups": {
            name: len(split_groups[name]) for name in ("train", "val", "test")
        },
        "test_sessions": len(test_sessions),
        "test_session_ids": sorted(test_sessions),
        "test_routes": len(test_routes),
        "test_route_ids": sorted(test_routes),
        "required_conditions": {
            condition: {
                "frames": condition_frames[condition],
                "capture_groups": len(condition_groups[condition]),
                "capture_group_ids": sorted(condition_groups[condition]),
            }
            for condition in REQUIRED_CONDITIONS
        },
    }
    checks = {
        "minimum_test_frames": observed["split_frames"]["test"]
        >= CANONICAL_GATES["minimum_test_frames"],
        "minimum_test_capture_groups": observed["split_capture_groups"]["test"]
        >= CANONICAL_GATES["minimum_test_capture_groups"],
        "minimum_test_sessions": observed["test_sessions"]
        >= CANONICAL_GATES["minimum_test_sessions"],
        "minimum_test_routes": observed["test_routes"]
        >= CANONICAL_GATES["minimum_test_routes"],
    }
    for condition in REQUIRED_CONDITIONS:
        checks[f"condition_{condition}_minimum_frames"] = (
            observed["required_conditions"][condition]["frames"]
            >= CANONICAL_GATES["minimum_condition_frames"]
        )
        checks[f"condition_{condition}_minimum_capture_groups"] = (
            observed["required_conditions"][condition]["capture_groups"]
            >= CANONICAL_GATES["minimum_condition_capture_groups"]
        )
    shortfalls = []

    def add_shortfall(name: str, observed_value: int, required: int) -> None:
        if observed_value < required:
            shortfalls.append({
                "gate": name,
                "observed": observed_value,
                "required": required,
                "minimum_additional": required - observed_value,
            })

    add_shortfall(
        "minimum_test_frames",
        observed["split_frames"]["test"],
        CANONICAL_GATES["minimum_test_frames"],
    )
    add_shortfall(
        "minimum_test_capture_groups",
        observed["split_capture_groups"]["test"],
        CANONICAL_GATES["minimum_test_capture_groups"],
    )
    add_shortfall(
        "minimum_test_sessions",
        observed["test_sessions"],
        CANONICAL_GATES["minimum_test_sessions"],
    )
    add_shortfall(
        "minimum_test_routes",
        observed["test_routes"],
        CANONICAL_GATES["minimum_test_routes"],
    )
    for condition in REQUIRED_CONDITIONS:
        metric = observed["required_conditions"][condition]
        add_shortfall(
            f"condition_{condition}_minimum_frames",
            metric["frames"],
            CANONICAL_GATES["minimum_condition_frames"],
        )
        add_shortfall(
            f"condition_{condition}_minimum_capture_groups",
            metric["capture_groups"],
            CANONICAL_GATES["minimum_condition_capture_groups"],
        )
    return {
        "schema": REPORT_SCHEMA,
        "canonical_gates": {
            **CANONICAL_GATES,
            "required_conditions": list(REQUIRED_CONDITIONS),
        },
        "observed": observed,
        "checks": checks,
        "shortfalls": shortfalls,
        "test_metadata_coverage_passed": all(checks.values()),
        "annotation_dependent_gates_not_evaluated": [
            "minimum_empty_frames_100",
            "minimum_instances_per_class_100",
            "minimum_dynamic_instances_100",
            "minimum_class_capture_groups_3",
            "minimum_0-3m_garbage_instances_50_from_3_groups",
            "minimum_3-6m_garbage_instances_50_from_3_groups",
            "minimum_6-10m_garbage_instances_50_from_3_groups",
            "per_condition_garbage_instances_20",
            "per_condition_obstacle_instances_10",
            "per_condition_empty_frames_10",
        ],
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit immutable target-capture metadata coverage before expensive annotation"
    )
    parser.add_argument("--capture-manifest", required=True, type=Path)
    parser.add_argument("--group-splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    capture_path = args.capture_manifest.resolve()
    splits_path = args.group_splits.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite capture coverage report: {output}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(splits, dict):
        raise ValueError("group splits must be an object")
    report = analyze_capture_metadata(capture, splits)
    report["capture_manifest"] = str(capture_path)
    report["capture_manifest_sha256"] = sha256_file(capture_path)
    report["group_splits"] = str(splits_path)
    report["group_splits_sha256"] = sha256_file(splits_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
