from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .hbm_dataset_evaluation import _match_counts, read_yolo_truth, sha256_file


REPORT_SCHEMA = "cleaner.vision-cross-domain-threshold-selection/1.0"


def load_prediction_domain(
    name: str,
    dataset_root: Path,
    split: str,
    predictions_path: Path,
) -> dict[str, Any]:
    predictions: list[dict[str, Any]] = []
    truth: dict[str, list[tuple[float, float, float, float]]] = {}
    image_hashes: list[str] = []
    for line_number, raw in enumerate(
        predictions_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("schema") != "cleaner.vision-s100p-hbm-predictions/1.0":
            raise ValueError(f"{predictions_path}:{line_number}: unexpected schema")
        image_id = str(row["image_id"])
        if image_id in truth:
            raise ValueError(f"duplicate image_id in {predictions_path}: {image_id}")
        label_path = dataset_root / "labels" / split / f"{Path(image_id).stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(label_path)
        boxes = read_yolo_truth(
            label_path,
            image_width=int(row["width"]),
            image_height=int(row["height"]),
        )
        if len(boxes) != int(row["ground_truth_count"]):
            raise ValueError(f"ground-truth count mismatch for {image_id}")
        truth[image_id] = boxes
        image_hashes.append(str(row["image_sha256"]))
        for prediction in row["predictions"]:
            predictions.append({
                "image_id": image_id,
                "score": float(prediction["score"]),
                "bbox_xyxy": [float(value) for value in prediction["bbox_xyxy"]],
            })
    if not truth:
        raise ValueError(f"no predictions in {predictions_path}")
    binding = hashlib.sha256(
        "".join(f"{value}\n" for value in image_hashes).encode("ascii")
    ).hexdigest()
    return {
        "name": name,
        "dataset_root": str(dataset_root),
        "split": split,
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "ordered_image_hash_binding_sha256": binding,
        "images": len(truth),
        "ground_truth": sum(len(value) for value in truth.values()),
        "prediction_count": len(predictions),
        "truth": truth,
        "predictions": predictions,
    }


def select_threshold(
    domains: Iterable[dict[str, Any]],
    *,
    thresholds: Iterable[float],
    minimum_recall: float,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    rows = list(domains)
    if not rows:
        raise ValueError("at least one validation domain is required")
    candidates = sorted({round(float(value), 9) for value in thresholds})
    if not candidates or any(not 0.0 <= value <= 1.0 for value in candidates):
        raise ValueError("thresholds must be in [0, 1]")
    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be in [0, 1]")
    sweep: list[dict[str, Any]] = []
    for threshold in candidates:
        metrics = {
            row["name"]: _match_counts(
                row["truth"],
                row["predictions"],
                iou_threshold=iou_threshold,
                score_threshold=threshold,
            )
            for row in rows
        }
        min_recall = min(float(value["recall"]) for value in metrics.values())
        min_f1 = min(float(value["f1"]) for value in metrics.values())
        mean_f1 = sum(float(value["f1"]) for value in metrics.values()) / len(metrics)
        sweep.append({
            "threshold": threshold,
            "metrics": metrics,
            "minimum_recall": min_recall,
            "minimum_f1": min_f1,
            "mean_f1": mean_f1,
            "recall_constraint_met": min_recall >= minimum_recall,
        })
    feasible = [row for row in sweep if row["recall_constraint_met"]]
    pool = feasible or sweep
    best_unconstrained = max(
        sweep,
        key=lambda row: (
            float(row["minimum_f1"]),
            float(row["mean_f1"]),
            float(row["threshold"]),
        ),
    )
    selected = max(
        pool,
        key=lambda row: (
            float(row["minimum_f1"]),
            float(row["mean_f1"]),
            float(row["threshold"]),
        ),
    )
    return {
        "selected": selected,
        "best_unconstrained": best_unconstrained,
        "recall_constraint_satisfied": bool(feasible),
        "sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select one litter threshold on validation domains only"
    )
    parser.add_argument(
        "--domain", action="append", nargs=4,
        metavar=("NAME", "DATASET_ROOT", "SPLIT", "PREDICTIONS"), required=True,
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    parser.add_argument("--threshold-min", type=float, default=0.001)
    parser.add_argument("--threshold-max", type=float, default=0.30)
    parser.add_argument("--threshold-step", type=float, default=0.001)
    args = parser.parse_args()
    if args.threshold_step <= 0 or args.threshold_min > args.threshold_max:
        parser.error("invalid threshold range")
    domains = [
        load_prediction_domain(name, Path(root), split, Path(predictions))
        for name, root, split, predictions in args.domain
    ]
    count = int(round((args.threshold_max - args.threshold_min) / args.threshold_step))
    thresholds = [args.threshold_min + index * args.threshold_step for index in range(count + 1)]
    result = select_threshold(
        domains, thresholds=thresholds, minimum_recall=args.minimum_recall
    )
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "selection_split_policy": "validation_only_test_never_used_for_selection",
        "minimum_recall_required_per_domain": args.minimum_recall,
        "domains": [
            {key: value for key, value in row.items() if key not in {"truth", "predictions"}}
            for row in domains
        ],
        **result,
        "target_camera_qualified": False,
        "motion_authorized": False,
    }
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": "completed",
        "output": str(output),
        "selected": report["selected"],
        "recall_constraint_satisfied": report["recall_constraint_satisfied"],
        "motion_authorized": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
