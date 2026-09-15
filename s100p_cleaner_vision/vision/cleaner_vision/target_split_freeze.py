from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .target_capture_manifest import (
    TARGET_CAPTURE_SCHEMA,
    TARGET_FINGERPRINT_SCHEMA,
    dataset_fingerprint,
)


PROPOSAL_SCHEMA = "sanitation-target-capture-split-proposal/1"
FREEZE_SCHEMA = "cleaner.target-capture-split-freeze/1.0"
SPLITS = ("train", "val", "test")
REQUIRED_CONDITIONS = ("backlight", "wet", "leaf_pile", "shadow")
CANONICAL_TEST_GATES = {
    "minimum_test_frames": 1000,
    "minimum_test_capture_groups": 10,
    "minimum_test_sessions": 3,
    "minimum_test_routes": 3,
    "minimum_condition_frames": 50,
    "minimum_condition_capture_groups": 3,
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: Any, label: str) -> str:
    result = str(value if value is not None else "").strip()
    if not result:
        raise ValueError(f"{label} must be non-empty")
    return result


def _source_frames(capture: Mapping[str, Any]) -> list[dict[str, Any]]:
    if capture.get("schema") != TARGET_CAPTURE_SCHEMA:
        raise ValueError("unsupported target capture schema")
    if capture.get("dataset_fingerprint_schema") != TARGET_FINGERPRINT_SCHEMA:
        raise ValueError("capture must use the current dataset fingerprint protocol")
    frames = capture.get("frames")
    if not isinstance(frames, list) or not frames or any(
        not isinstance(frame, dict) for frame in frames
    ):
        raise ValueError("capture manifest must contain frame objects")
    if capture.get("dataset_fingerprint_sha256") != dataset_fingerprint(frames):
        raise ValueError("capture dataset fingerprint changed")
    return frames


def _validate_proposal(
    capture: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> dict[str, str]:
    if proposal.get("schema") != PROPOSAL_SCHEMA:
        raise ValueError("unsupported split proposal schema")
    if proposal.get("proposal_ready_for_human_review") is not True:
        raise ValueError("split proposal is not ready for human review")
    if proposal.get("target_vehicle_qualified") is not False:
        raise ValueError("split proposal contains a forbidden qualification claim")
    if proposal.get("motion_authorized") is not False:
        raise ValueError("split proposal contains a forbidden motion claim")
    policy = proposal.get("policy")
    if not isinstance(policy, dict):
        raise ValueError("split proposal policy is missing")
    if (
        policy.get("image_or_annotation_content_used") is not False
        or policy.get("proposal_is_frozen_split") is not False
    ):
        raise ValueError("split proposal must be metadata-only and not already frozen")
    source = proposal.get("source")
    if not isinstance(source, dict):
        raise ValueError("split proposal source is missing")
    if (
        source.get("dataset_fingerprint_schema") != TARGET_FINGERPRINT_SCHEMA
        or source.get("dataset_fingerprint_sha256")
        != capture.get("dataset_fingerprint_sha256")
    ):
        raise ValueError("split proposal does not bind the capture fingerprint")
    raw = proposal.get("group_splits")
    if not isinstance(raw, dict):
        raise ValueError("split proposal has no group assignments")
    assignments = {str(key): str(value) for key, value in raw.items()}
    groups = {str(frame.get("capture_group", "")) for frame in _source_frames(capture)}
    if "" in groups or set(assignments) != groups:
        raise ValueError("split proposal must assign every capture group exactly once")
    if any(value not in SPLITS for value in assignments.values()):
        raise ValueError("split assignments must be train, val or test")
    if set(assignments.values()) != set(SPLITS):
        raise ValueError("frozen dataset must contain train, val and test groups")
    return assignments


def audit_test_metadata(
    capture: Mapping[str, Any], assignments: Mapping[str, str]
) -> dict[str, Any]:
    """Recompute canonical test coverage instead of trusting proposal booleans."""
    frames = _source_frames(capture)
    defaults = capture.get("capture", {})
    if not isinstance(defaults, dict):
        raise ValueError("capture defaults must be an object")
    default_conditions = defaults.get("conditions", [])
    if not isinstance(default_conditions, list):
        raise ValueError("capture default conditions must be an array")
    ids: set[str] = set()
    hashes: set[str] = set()
    group_identity: dict[str, tuple[str, str, str, str]] = {}
    split_frames: Counter[str] = Counter()
    split_groups: dict[str, set[str]] = defaultdict(set)
    test_sessions: set[str] = set()
    test_routes: set[str] = set()
    condition_frames: Counter[str] = Counter()
    condition_groups: dict[str, set[str]] = defaultdict(set)
    for frame in frames:
        image_id = _text(frame.get("image_id"), "image_id")
        digest = _text(frame.get("sha256"), f"sha256 for {image_id}").lower()
        if image_id in ids or not _SHA256.fullmatch(digest) or digest in hashes:
            raise ValueError("capture image identities and hashes must be unique and valid")
        ids.add(image_id)
        hashes.add(digest)
        group = _text(frame.get("capture_group"), f"capture_group for {image_id}")
        embedded = str(frame.get("split", "unassigned"))
        if embedded != "unassigned":
            raise ValueError("only an unassigned source capture may be frozen")
        split = assignments[group]
        session = _text(
            frame.get("capture_session") or defaults.get("session"),
            f"capture_session for {image_id}",
        )
        route = _text(
            frame.get("capture_route") or defaults.get("route"),
            f"capture_route for {image_id}",
        )
        camera = _text(
            frame.get("camera_id") or defaults.get("camera_id"),
            f"camera_id for {image_id}",
        )
        source_video = _text(
            frame.get("source_video_sha256"), f"source_video_sha256 for {image_id}"
        ).lower()
        if not _SHA256.fullmatch(source_video):
            raise ValueError("source video SHA-256 is invalid")
        identity = (session, route, camera, source_video)
        if group in group_identity and group_identity[group] != identity:
            raise ValueError(f"capture provenance changes within group {group}")
        group_identity[group] = identity
        raw_conditions = frame.get("conditions") or default_conditions
        if not isinstance(raw_conditions, list):
            raise ValueError(f"conditions must be an array for {image_id}")
        conditions = {
            str(value).strip() for value in raw_conditions if str(value).strip()
        }
        split_frames[split] += 1
        split_groups[split].add(group)
        if split == "test":
            test_sessions.add(session)
            test_routes.add(route)
            for condition in conditions:
                condition_frames[condition] += 1
                condition_groups[condition].add(group)
    checks = {
        "minimum_test_frames": (
            split_frames["test"] >= CANONICAL_TEST_GATES["minimum_test_frames"]
        ),
        "minimum_test_capture_groups": (
            len(split_groups["test"])
            >= CANONICAL_TEST_GATES["minimum_test_capture_groups"]
        ),
        "minimum_test_sessions": (
            len(test_sessions) >= CANONICAL_TEST_GATES["minimum_test_sessions"]
        ),
        "minimum_test_routes": (
            len(test_routes) >= CANONICAL_TEST_GATES["minimum_test_routes"]
        ),
    }
    for condition in REQUIRED_CONDITIONS:
        checks[f"condition_{condition}_minimum_frames"] = (
            condition_frames[condition]
            >= CANONICAL_TEST_GATES["minimum_condition_frames"]
        )
        checks[f"condition_{condition}_minimum_capture_groups"] = (
            len(condition_groups[condition])
            >= CANONICAL_TEST_GATES["minimum_condition_capture_groups"]
        )
    return {
        "canonical_gates": {
            **CANONICAL_TEST_GATES,
            "required_conditions": list(REQUIRED_CONDITIONS),
        },
        "observed": {
            "split_frames": {name: split_frames[name] for name in SPLITS},
            "split_capture_groups": {
                name: len(split_groups[name]) for name in SPLITS
            },
            "test_sessions": len(test_sessions),
            "test_routes": len(test_routes),
            "required_conditions": {
                condition: {
                    "frames": condition_frames[condition],
                    "capture_groups": len(condition_groups[condition]),
                }
                for condition in REQUIRED_CONDITIONS
            },
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def build_frozen_manifest(
    capture: Mapping[str, Any],
    proposal: Mapping[str, Any],
    *,
    reviewer: str,
    capture_sha256: str,
    proposal_sha256: str,
) -> dict[str, Any]:
    reviewer_name = _text(reviewer, "reviewer")
    if not _SHA256.fullmatch(capture_sha256) or not _SHA256.fullmatch(proposal_sha256):
        raise ValueError("source artifacts require lowercase SHA-256 values")
    assignments = _validate_proposal(capture, proposal)
    coverage = audit_test_metadata(capture, assignments)
    if not coverage["passed"]:
        failed = sorted(name for name, passed in coverage["checks"].items() if not passed)
        raise ValueError("canonical frozen-test metadata gates failed: " + ", ".join(failed))
    result = deepcopy(dict(capture))
    for frame in result["frames"]:
        frame["split"] = assignments[str(frame["capture_group"])]
    videos = result.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("capture manifest must contain video provenance records")
    video_groups: set[str] = set()
    for video in videos:
        if not isinstance(video, dict):
            raise ValueError("capture video provenance records must be objects")
        group = _text(video.get("capture_group"), "video capture_group")
        if group in video_groups or group not in assignments:
            raise ValueError("capture video groups must be unique and known")
        video_groups.add(group)
        if str(video.get("split", "unassigned")) != "unassigned":
            raise ValueError("source video records must still be unassigned")
        video["split"] = assignments[group]
    if video_groups != set(assignments):
        raise ValueError("video provenance must cover every capture group")
    source_fingerprint = str(capture["dataset_fingerprint_sha256"])
    result["dataset_fingerprint_sha256"] = dataset_fingerprint(result["frames"])
    result["split_policy"] = {
        "name": "human_reviewed_group_atomic_frozen_v1",
        "invariant": "every source-video capture_group belongs to exactly one immutable split",
        "frozen": True,
        "test_model_inference_before_ground_truth": False,
    }
    result["frozen_split"] = {
        "schema": FREEZE_SCHEMA,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer_name,
        "source_capture_sha256": capture_sha256,
        "source_dataset_fingerprint_sha256": source_fingerprint,
        "split_proposal_sha256": proposal_sha256,
        "group_assignment_sha256": hashlib.sha256(json.dumps(
            assignments, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "test_metadata_coverage": coverage,
        "test_access_policy": (
            "No preannotation, training, active learning, checkpoint selection or "
            "threshold selection may read the test split. Test model inference begins "
            "only after isolated human ground truth is signed and frozen."
        ),
        "target_vehicle_accuracy_qualified": False,
        "map_write_allowed": False,
        "motion_authorized": False,
    }
    warnings = list(result.get("warnings", []))
    warnings.append("The group split is frozen; changing any assignment creates a new dataset lineage.")
    warnings.append("A frozen split is not model accuracy, localization, map or motion qualification.")
    result["warnings"] = warnings
    return result


def freeze_from_files(
    capture_manifest: str | Path,
    split_proposal: str | Path,
    output: str | Path,
    *,
    reviewer: str,
) -> dict[str, Any]:
    capture_path = Path(capture_manifest).resolve()
    proposal_path = Path(split_proposal).resolve()
    output_path = Path(output).resolve()
    if output_path.exists():
        raise FileExistsError("frozen split output is immutable; choose a new path")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    result = build_frozen_manifest(
        capture,
        proposal,
        reviewer=reviewer,
        capture_sha256=_sha256(capture_path),
        proposal_sha256=_sha256(proposal_path),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    with output_path.open("xb") as stream:
        stream.write(encoded)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cleaner-vision-freeze-target-split",
        description="Freeze a reviewed, group-atomic target-vehicle train/val/test split",
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--split-proposal", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args(argv)
    result = freeze_from_files(
        args.capture_manifest,
        args.split_proposal,
        args.output,
        reviewer=args.reviewer,
    )
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "dataset_fingerprint_sha256": result["dataset_fingerprint_sha256"],
        "test_metadata_coverage_passed": result["frozen_split"]
        ["test_metadata_coverage"]["passed"],
        "target_vehicle_accuracy_qualified": False,
        "map_write_allowed": False,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
