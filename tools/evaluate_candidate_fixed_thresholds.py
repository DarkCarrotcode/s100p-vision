from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.evaluation import evaluate_records
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import IMAGE_SUFFIXES, sha256, yolo_truth


def micro_metrics(rows: dict[str, dict]) -> dict[str, float | int]:
    tp = sum(int(row["tp"]) for row in rows.values())
    fp = sum(int(row["fp"]) for row in rows.values())
    fn = sum(int(row["fn"]) for row in rows.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose a frozen candidate model on test at validation-selected class thresholds"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--threshold-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    args = parser.parse_args()

    paths = [
        args.model.resolve(), args.dataset.resolve(), args.dataset_report.resolve(),
        args.selection_report.resolve(), args.threshold_report.resolve(),
    ]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"required input does not exist: {path}")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite frozen diagnostic: {output}")

    model, dataset, dataset_report, selection_report, threshold_report = paths
    selection = json.loads(selection_report.read_text(encoding="utf-8"))
    thresholds = json.loads(threshold_report.read_text(encoding="utf-8"))
    model_hash = sha256(model)
    if (
        selection.get("selection_split") != "val"
        or selection.get("selected_sha256") != model_hash
        or Path(selection.get("selected_model", "")).resolve() != model
    ):
        raise ValueError("model is not bound to the validation checkpoint selection")
    if (
        thresholds.get("schema") != "sanitation-candidate-thresholds/1"
        or thresholds.get("selection_split") != "val"
        or thresholds.get("model_sha256") != model_hash
        or tuple(thresholds.get("classes", {})) != EXPECTED_CLASSES
        or thresholds.get("dataset_yaml_sha256") != sha256(dataset)
        or thresholds.get("dataset_report_sha256") != sha256(dataset_report)
        or thresholds.get("checkpoint_selection_report_sha256") != sha256(selection_report)
    ):
        raise ValueError("thresholds are not validation-selected and model-bound")

    root = dataset.parent
    images = sorted(
        path for path in (root / "images" / "test").iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    truth = yolo_truth(images, root / "labels" / "test")
    inference_floor = float(thresholds["inference_floor"])
    detector = UltralyticsDetector(
        str(model), confidence=inference_floor, image_size=args.image_size,
        max_detections=1000,
    )
    if detector.class_names != EXPECTED_CLASSES:
        raise ValueError(f"model classes do not match {EXPECTED_CLASSES}")
    predictions = []
    for index, image_path in enumerate(images, 1):
        predictions.extend(
            {"image_id": image_path.name, **item.to_dict()}
            for item in detector.predict(str(image_path))
        )
        print(f"test inference {index}/{len(images)}: {image_path.name}")

    classes = {}
    for label in EXPECTED_CLASSES:
        threshold = float(thresholds["classes"][label]["threshold"])
        result = evaluate_records(
            [row for row in truth if row["label"] == label],
            [
                row for row in predictions
                if row["label"] == label and float(row["score"]) >= threshold
            ],
            iou_threshold=0.50,
        )["per_class"][label]
        classes[label] = {"threshold": threshold, **result}
    report = {
        "schema": "sanitation-candidate-fixed-threshold-test/1",
        "split": "test",
        "model": str(model),
        "model_sha256": model_hash,
        "dataset_yaml": str(dataset),
        "dataset_yaml_sha256": sha256(dataset),
        "dataset_report": str(dataset_report),
        "dataset_report_sha256": sha256(dataset_report),
        "checkpoint_selection_report": str(selection_report),
        "checkpoint_selection_report_sha256": sha256(selection_report),
        "threshold_report": str(threshold_report),
        "threshold_report_sha256": sha256(threshold_report),
        "image_size": args.image_size,
        "test_images": len(images),
        "inference_floor": inference_floor,
        "matching": "greedy score-ordered same-class box IoU >= 0.50",
        "classes": classes,
        "micro": micro_metrics(classes),
        "test_usage_policy": (
            "Diagnostic only. These test metrics must not select a checkpoint, threshold, "
            "augmentation, class balance, or training hyperparameter."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"micro": report["micro"], "classes": classes}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
