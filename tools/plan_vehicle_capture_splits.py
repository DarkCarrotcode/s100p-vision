from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from tools.audit_vehicle_capture_metadata_coverage import (
    CANONICAL_GATES,
    CAPTURE_SCHEMA,
    REQUIRED_CONDITIONS,
    analyze_capture_metadata,
)
from tools.prepare_vehicle_video import FINGERPRINT_SCHEMA, dataset_fingerprint, sha256_file


SCHEMA = "sanitation-target-capture-split-proposal/1"


def _stable_rank(seed: str, group: str) -> str:
    return hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest()


def _text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def summarize_groups(capture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if capture.get("schema") != CAPTURE_SCHEMA:
        raise ValueError("unsupported target capture schema")
    if capture.get("dataset_fingerprint_schema") != FINGERPRINT_SCHEMA:
        raise ValueError("capture manifest must use the current /2 dataset fingerprint")
    frames = capture.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("capture manifest must contain frames")
    if capture.get("dataset_fingerprint_sha256") != dataset_fingerprint(frames):
        raise ValueError("capture dataset fingerprint changed")
    defaults = capture.get("capture", {})
    if not isinstance(defaults, dict):
        raise ValueError("capture defaults must be an object")
    default_conditions = defaults.get("conditions", [])
    if not isinstance(default_conditions, list):
        raise ValueError("global conditions must be a list")

    rows: dict[str, dict[str, Any]] = {}
    image_ids: set[str] = set()
    image_hashes: set[str] = set()
    video_groups: dict[str, str] = {}
    for frame in frames:
        image_id = _text(frame.get("image_id"))
        if not image_id or image_id in image_ids:
            raise ValueError("capture image identities are missing or duplicated")
        image_ids.add(image_id)
        image_hash = _text(frame.get("sha256")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", image_hash):
            raise ValueError(f"invalid image sha256 for frame {image_id}")
        if image_hash in image_hashes:
            raise ValueError(f"duplicate image content sha256: {image_hash}")
        image_hashes.add(image_hash)
        group = _text(frame.get("capture_group"))
        if not group:
            raise ValueError(f"capture_group is required for frame {image_id}")
        session = _text(frame.get("capture_session") or defaults.get("session"))
        route = _text(frame.get("capture_route") or defaults.get("route"))
        camera = _text(frame.get("camera_id") or defaults.get("camera_id"))
        video = _text(frame.get("source_video_sha256"))
        if not all((session, route, camera, video)):
            raise ValueError(f"incomplete capture provenance for frame {image_id}")
        previous_group = video_groups.setdefault(video, group)
        if previous_group != group:
            raise ValueError(
                f"source video sha256 is assigned to multiple capture groups: "
                f"{previous_group}, {group}"
            )
        embedded = _text(frame.get("split") or "unassigned")
        if embedded != "unassigned":
            raise ValueError(
                "split proposal requires an unassigned manifest; refusing to replace an existing split"
            )
        conditions = frame.get("conditions")
        if conditions is None or conditions == []:
            conditions = default_conditions
        if not isinstance(conditions, list):
            raise ValueError(f"frame conditions must be a list: {image_id}")
        condition_set = {_text(value) for value in conditions if _text(value)}
        identity = (session, route, camera, video)
        row = rows.setdefault(
            group,
            {
                "capture_group": group,
                "session": session,
                "route": route,
                "camera_id": camera,
                "source_video_sha256": video,
                "frames": 0,
                "condition_frames": Counter(),
            },
        )
        previous_identity = (
            row["session"],
            row["route"],
            row["camera_id"],
            row["source_video_sha256"],
        )
        if previous_identity != identity:
            raise ValueError(f"capture provenance changes within group {group}")
        row["frames"] += 1
        row["condition_frames"].update(condition_set)
    return rows


def _support(groups: dict[str, dict[str, Any]], selected: set[str]) -> dict[str, Any]:
    condition_frames = Counter()
    condition_groups: dict[str, set[str]] = defaultdict(set)
    for group in selected:
        row = groups[group]
        for condition, count in row["condition_frames"].items():
            condition_frames[condition] += int(count)
            if count:
                condition_groups[condition].add(group)
    return {
        "frames": sum(int(groups[group]["frames"]) for group in selected),
        "capture_groups": len(selected),
        "sessions": len({groups[group]["session"] for group in selected}),
        "routes": len({groups[group]["route"] for group in selected}),
        "conditions": {
            condition: {
                "frames": condition_frames[condition],
                "capture_groups": len(condition_groups[condition]),
            }
            for condition in REQUIRED_CONDITIONS
        },
    }


def _test_deficits(support: dict[str, Any]) -> dict[str, int]:
    deficits = {
        "frames": max(0, CANONICAL_GATES["minimum_test_frames"] - support["frames"]),
        "capture_groups": max(
            0,
            CANONICAL_GATES["minimum_test_capture_groups"] - support["capture_groups"],
        ),
        "sessions": max(0, CANONICAL_GATES["minimum_test_sessions"] - support["sessions"]),
        "routes": max(0, CANONICAL_GATES["minimum_test_routes"] - support["routes"]),
    }
    for condition in REQUIRED_CONDITIONS:
        metric = support["conditions"][condition]
        deficits[f"condition_{condition}_frames"] = max(
            0, CANONICAL_GATES["minimum_condition_frames"] - metric["frames"]
        )
        deficits[f"condition_{condition}_capture_groups"] = max(
            0,
            CANONICAL_GATES["minimum_condition_capture_groups"]
            - metric["capture_groups"],
        )
    return deficits


def _test_candidate_score(
    groups: dict[str, dict[str, Any]], selected: set[str], candidate: str
) -> float:
    before = _test_deficits(_support(groups, selected))
    after = _test_deficits(_support(groups, selected | {candidate}))
    denominators = {
        "frames": CANONICAL_GATES["minimum_test_frames"],
        "capture_groups": CANONICAL_GATES["minimum_test_capture_groups"],
        "sessions": CANONICAL_GATES["minimum_test_sessions"],
        "routes": CANONICAL_GATES["minimum_test_routes"],
    }
    weights = {"frames": 1.0, "capture_groups": 3.0, "sessions": 3.0, "routes": 3.0}
    score = 0.0
    for name, denominator in denominators.items():
        score += weights[name] * (before[name] - after[name]) / denominator
    for condition in REQUIRED_CONDITIONS:
        frame_key = f"condition_{condition}_frames"
        group_key = f"condition_{condition}_capture_groups"
        score += 2.0 * (before[frame_key] - after[frame_key]) / CANONICAL_GATES[
            "minimum_condition_frames"
        ]
        score += 3.0 * (before[group_key] - after[group_key]) / CANONICAL_GATES[
            "minimum_condition_capture_groups"
        ]
    return score


def _select_test_groups(
    groups: dict[str, dict[str, Any]], *, seed: str, reserve_groups: int
) -> tuple[set[str], str]:
    selected: set[str] = set()
    while any(_test_deficits(_support(groups, selected)).values()):
        candidates = sorted(set(groups) - selected)
        if len(groups) - len(selected) <= reserve_groups:
            return selected, "insufficient_groups_after_train_validation_reservation"
        ranked = sorted(
            candidates,
            key=lambda group: (
                -_test_candidate_score(groups, selected, group),
                _stable_rank(seed, group),
                group,
            ),
        )
        best = ranked[0]
        if _test_candidate_score(groups, selected, best) <= 0.0:
            return selected, "remaining_groups_do_not_reduce_test_deficits"
        selected.add(best)
    return selected, "coverage_satisfied"


def _select_validation_groups(
    groups: dict[str, dict[str, Any]],
    remaining: set[str],
    *,
    seed: str,
    target_frames: int,
    minimum_groups: int,
    reserve_train_groups: int,
) -> set[str]:
    selected: set[str] = set()
    while len(selected) < minimum_groups or _support(groups, selected)["frames"] < target_frames:
        candidates = remaining - selected
        if len(candidates) <= reserve_train_groups:
            break
        current = _support(groups, selected)

        def score(group: str) -> tuple[float, str, str]:
            row = groups[group]
            frame_gain = min(int(row["frames"]), max(0, target_frames - current["frames"]))
            value = frame_gain / max(1, target_frames)
            if row["session"] not in {groups[g]["session"] for g in selected}:
                value += 2.0
            if row["route"] not in {groups[g]["route"] for g in selected}:
                value += 2.0
            represented = {
                condition
                for g in selected
                for condition, count in groups[g]["condition_frames"].items()
                if count
            }
            value += 0.25 * sum(
                1 for condition, count in row["condition_frames"].items()
                if count and condition not in represented
            )
            return (-value, _stable_rank(f"{seed}:val", group), group)

        selected.add(sorted(candidates, key=score)[0])
    return selected


def plan_capture_splits(
    capture: dict[str, Any],
    *,
    seed: str = "target-vehicle-split-v1",
    validation_fraction: float = 0.15,
    minimum_validation_groups: int = 3,
    minimum_train_groups: int = 3,
) -> dict[str, Any]:
    if not math.isfinite(validation_fraction) or not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be finite and between 0 and 0.5")
    if minimum_validation_groups <= 0 or minimum_train_groups <= 0:
        raise ValueError("minimum train/validation groups must be positive")
    if not seed.strip():
        raise ValueError("seed must be non-empty")
    groups = summarize_groups(capture)
    reserve = minimum_validation_groups + minimum_train_groups
    test, test_reason = _select_test_groups(groups, seed=seed, reserve_groups=reserve)
    maximal_support = _support(groups, set(groups))
    maximal_deficits = _test_deficits(maximal_support)
    selected_support = _support(groups, test)
    selected_deficits = _test_deficits(selected_support)
    test_ready = not any(selected_deficits.values())
    remaining = set(groups) - test
    target_validation_frames = math.ceil(
        sum(int(row["frames"]) for row in groups.values()) * validation_fraction
    )
    validation = set()
    if test_ready:
        validation = _select_validation_groups(
            groups,
            remaining,
            seed=seed,
            target_frames=target_validation_frames,
            minimum_groups=minimum_validation_groups,
            reserve_train_groups=minimum_train_groups,
        )
    train = remaining - validation if test_ready else set()
    proposal_ready = (
        test_ready
        and len(validation) >= minimum_validation_groups
        and _support(groups, validation)["frames"] >= target_validation_frames
        and len(train) >= minimum_train_groups
    )
    splits = None
    audit = None
    if proposal_ready:
        splits = {
            group: "test" if group in test else "val" if group in validation else "train"
            for group in sorted(groups)
        }
        audit = analyze_capture_metadata(capture, splits)
        if not audit["test_metadata_coverage_passed"]:
            raise RuntimeError("internal split proposal failed canonical metadata audit")
    return {
        "schema": SCHEMA,
        "policy": {
            "name": "deterministic_metadata_only_group_split_proposal",
            "seed": seed,
            "validation_fraction": validation_fraction,
            "minimum_validation_groups": minimum_validation_groups,
            "minimum_train_groups": minimum_train_groups,
            "image_or_annotation_content_used": False,
            "proposal_is_frozen_split": False,
        },
        "source": {
            "dataset_fingerprint_schema": capture["dataset_fingerprint_schema"],
            "dataset_fingerprint_sha256": capture["dataset_fingerprint_sha256"],
            "frames": sum(int(row["frames"]) for row in groups.values()),
            "capture_groups": len(groups),
        },
        "maximal_all_groups_as_test_diagnostic": {
            "support": maximal_support,
            "deficits": maximal_deficits,
            "canonical_test_coverage_possible_without_reservations": not any(
                maximal_deficits.values()
            ),
        },
        "selection": {
            "test_reason": test_reason,
            "test": _support(groups, test),
            "validation": _support(groups, validation),
            "train": _support(groups, train),
            "test_deficits": selected_deficits,
            "target_validation_frames": target_validation_frames,
        },
        "group_splits": splits,
        "proposal_ready_for_human_review": proposal_ready,
        "canonical_test_metadata_audit": audit,
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Propose leakage-safe target capture splits using immutable metadata only"
    )
    parser.add_argument("--capture-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--group-splits-output",
        type=Path,
        help="Write the plain group-to-split proposal only when all proposal gates pass",
    )
    parser.add_argument("--seed", default="target-vehicle-split-v1")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--minimum-validation-groups", type=int, default=3)
    parser.add_argument("--minimum-train-groups", type=int, default=3)
    args = parser.parse_args()
    capture_path = args.capture_manifest.resolve()
    output = args.output.resolve()
    split_output = args.group_splits_output.resolve() if args.group_splits_output else None
    if output.exists():
        raise FileExistsError(f"refusing to overwrite split proposal: {output}")
    if split_output is not None and split_output.exists():
        raise FileExistsError(f"refusing to overwrite group split proposal: {split_output}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    report = plan_capture_splits(
        capture,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        minimum_validation_groups=args.minimum_validation_groups,
        minimum_train_groups=args.minimum_train_groups,
    )
    report["source"]["capture_manifest"] = str(capture_path)
    report["source"]["capture_manifest_sha256"] = sha256_file(capture_path)
    if split_output is not None and report["proposal_ready_for_human_review"]:
        split_output.parent.mkdir(parents=True, exist_ok=True)
        split_output.write_text(
            json.dumps(report["group_splits"], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["group_splits_artifact"] = {
            "path": str(split_output),
            "sha256": sha256_file(split_output),
            "status": "proposal_requires_human_review_before_freeze",
        }
    else:
        report["group_splits_artifact"] = None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["proposal_ready_for_human_review"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
