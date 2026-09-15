from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .hbm_dataset_evaluation import sha256_file
from .hbm_obstacle_dataset_evaluation import (
    CLASSES,
    _prf,
    match_instances,
    read_yolo_polygons,
)


REPORT_SCHEMA = "cleaner.vision-obstacle-hbm-validation-threshold-diagnostic/1.0"


def load_records(dataset_root: Path, split: str, predictions_path: Path) -> list[dict[str, Any]]:
    records = []
    seen: set[str] = set()
    for line_number, raw in enumerate(predictions_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("schema") != "cleaner.vision-s100p-obstacle-hbm-predictions/1.0":
            raise ValueError(f"{predictions_path}:{line_number}: unexpected schema")
        image_id = str(row["image_id"])
        if image_id in seen:
            raise ValueError(f"duplicate image {image_id}")
        seen.add(image_id)
        truth = read_yolo_polygons(
            dataset_root / "labels" / split / f"{Path(image_id).stem}.txt",
            width=int(row["width"]), height=int(row["height"]),
        )
        predictions = [
            {
                "class_id": int(item["class_id"]),
                "score": float(item["score"]),
                "bbox": tuple(float(value) for value in item["bbox_xyxy"]),
                "polygon": tuple(
                    tuple(float(value) for value in point)
                    for point in item["polygon_xy"]
                ),
            }
            for item in row["predictions"]
        ]
        records.append({
            "image_id": image_id, "width": int(row["width"]),
            "height": int(row["height"]), "truth": truth,
            "predictions": predictions,
        })
    if not records:
        raise ValueError("prediction file is empty")
    return records


def metrics_for(
    records: list[dict[str, Any]], *, class_id: int, threshold: float, metric: str
) -> dict[str, float | int]:
    totals = [0, 0, 0]
    for record in records:
        counts = match_instances(
            record["truth"], record["predictions"], class_id=class_id,
            score_threshold=threshold, iou_threshold=0.5,
            width=record["width"], height=record["height"], metric=metric,
        )
        for index, value in enumerate(counts):
            totals[index] += value
    return _prf(*totals)


def select_for_class(
    records: list[dict[str, Any]], *, class_id: int,
    thresholds: list[float], minimum_recall: float,
) -> dict[str, Any]:
    sweep = []
    for threshold in thresholds:
        metrics = metrics_for(records, class_id=class_id, threshold=threshold, metric="bbox")
        sweep.append({
            "threshold": threshold,
            "bbox_iou50": metrics,
            "recall_constraint_met": float(metrics["recall"]) >= minimum_recall,
        })
    best_f1 = max(
        sweep,
        key=lambda row: (
            float(row["bbox_iou50"]["f1"]),
            float(row["bbox_iou50"]["precision"]),
            float(row["threshold"]),
        ),
    )
    feasible = [row for row in sweep if row["recall_constraint_met"]]
    recall_candidate = max(
        feasible,
        key=lambda row: (
            float(row["bbox_iou50"]["precision"]),
            float(row["bbox_iou50"]["f1"]),
            float(row["threshold"]),
        ),
    ) if feasible else None
    for candidate in (best_f1, recall_candidate):
        if candidate is not None:
            candidate["mask_iou50"] = metrics_for(
                records, class_id=class_id,
                threshold=float(candidate["threshold"]), metric="mask",
            )
    return {
        "best_bbox_f1": best_f1,
        "highest_precision_meeting_recall_constraint": recall_candidate,
        "recall_constraint_satisfied": bool(feasible),
        "sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    parser.add_argument("--threshold-min", type=float, default=0.01)
    parser.add_argument("--threshold-max", type=float, default=0.40)
    parser.add_argument("--threshold-step", type=float, default=0.005)
    args = parser.parse_args()
    if args.split != "val":
        raise SystemExit("threshold diagnostic is restricted to the validation split")
    if args.threshold_step <= 0 or args.threshold_min > args.threshold_max:
        raise SystemExit("invalid threshold range")
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    predictions_path = Path(args.predictions).resolve()
    records = load_records(Path(args.dataset_root).resolve(), args.split, predictions_path)
    count = int(round((args.threshold_max - args.threshold_min) / args.threshold_step))
    thresholds = [round(args.threshold_min + index * args.threshold_step, 9) for index in range(count + 1)]
    selections = {
        CLASSES[class_id]: select_for_class(
            records, class_id=class_id, thresholds=thresholds,
            minimum_recall=args.minimum_recall,
        )
        for class_id in (0, 1)
    }
    report = {
        "schema": REPORT_SCHEMA,
        "status": "diagnostic_only",
        "selection_split": "validation",
        "independent_test_split_available": False,
        "predictions": {"path": str(predictions_path), "sha256": sha256_file(predictions_path)},
        "images": len(records),
        "minimum_recall_requested": args.minimum_recall,
        "selection": selections,
        "use_policy": "auxiliary_occupancy_evidence_with_temporal_confirmation_only",
        "independent_collision_sensor_required": True,
        "target_camera_qualified": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "selection": {
            name: {
                "best_bbox_f1": value["best_bbox_f1"],
                "highest_precision_meeting_recall_constraint": value["highest_precision_meeting_recall_constraint"],
                "recall_constraint_satisfied": value["recall_constraint_satisfied"],
            }
            for name, value in selections.items()
        },
        "motion_authorized": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
