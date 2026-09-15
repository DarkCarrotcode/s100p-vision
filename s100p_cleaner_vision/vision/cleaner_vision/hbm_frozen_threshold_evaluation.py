from __future__ import annotations

import argparse
import json
from pathlib import Path

from .hbm_dataset_evaluation import _match_counts, sha256_file
from .hbm_threshold_selection import load_prediction_domain


REPORT_SCHEMA = "cleaner.vision-frozen-threshold-test-evaluation/1.0"


def resolve_frozen_threshold(selection: dict, selection_key: str) -> float:
    if selection.get("schema") != "cleaner.vision-cross-domain-threshold-selection/1.0":
        raise ValueError("unexpected threshold selection schema")
    if selection.get("selection_split_policy") != "validation_only_test_never_used_for_selection":
        raise ValueError("threshold selection is not bound to validation-only policy")
    if selection_key not in {"selected", "best_unconstrained"}:
        raise ValueError("unsupported frozen threshold selection key")
    node = selection.get(selection_key)
    if not isinstance(node, dict) or "threshold" not in node:
        raise ValueError("frozen threshold selection node is incomplete")
    threshold = float(node["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("frozen threshold must be in [0, 1]")
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply a validation-selected threshold to held-out HBM predictions"
    )
    parser.add_argument(
        "--domain", action="append", nargs=4,
        metavar=("NAME", "DATASET_ROOT", "SPLIT", "PREDICTIONS"), required=True,
    )
    parser.add_argument("--threshold-selection", required=True)
    parser.add_argument(
        "--selection-key", choices=("selected", "best_unconstrained"),
        default="selected",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    selection_path = Path(args.threshold_selection).resolve()
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    threshold = resolve_frozen_threshold(selection, args.selection_key)
    domains = [
        load_prediction_domain(name, Path(root), split, Path(predictions))
        for name, root, split, predictions in args.domain
    ]
    for domain in domains:
        if domain["split"] != "test":
            raise ValueError("frozen threshold evaluation accepts test splits only")
    metrics = {
        domain["name"]: _match_counts(
            domain["truth"], domain["predictions"],
            iou_threshold=0.5, score_threshold=threshold,
        )
        for domain in domains
    }
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "threshold": threshold,
        "threshold_selection": {
            "path": str(selection_path),
            "sha256": sha256_file(selection_path),
            "policy": selection["selection_split_policy"],
            "selection_key": args.selection_key,
            "recall_constraint_satisfied": bool(
                selection["recall_constraint_satisfied"]
            ),
        },
        "domains": [
            {key: value for key, value in domain.items() if key not in {"truth", "predictions"}}
            for domain in domains
        ],
        "fixed_iou50": metrics,
        "use_policy": (
            "candidate_generation_only_requires_temporal_confirmation_and_secondary_filter"
            if args.selection_key == "selected"
            else "promotion_score_gate_after_temporal_ground_and_safety_gates"
        ),
        "target_camera_qualified": False,
        "motion_authorized": False,
    }
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps({
        "status": "completed", "threshold": threshold,
        "fixed_iou50": metrics, "motion_authorized": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
