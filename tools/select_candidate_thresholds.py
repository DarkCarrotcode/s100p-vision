from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.evaluation import evaluate_records
from tools.select_candidate_checkpoint import EXPECTED_CLASSES


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_threshold(
    curve: list[dict], *, minimum_recall: float,
) -> tuple[dict, bool, str]:
    if not curve:
        raise ValueError("threshold curve cannot be empty")
    feasible = [row for row in curve if float(row["recall"]) >= minimum_recall]
    if feasible:
        return (
            max(feasible, key=lambda row: (row["f1"], row["precision"], row["threshold"])),
            True,
            "maximum validation F1 among points satisfying minimum recall",
        )
    return (
        max(curve, key=lambda row: (row["recall"], row["f1"], row["precision"], row["threshold"])),
        False,
        "recall constraint unmet; maximum validation recall retained for diagnosis only",
    )


def yolo_truth(images: list[Path], labels_dir: Path) -> list[dict]:
    truth: list[dict] = []
    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"missing label for validation image: {image_path.name}")
        with Image.open(image_path) as image:
            width, height = image.size
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"{label_path}:{line_number} is not a YOLO detection row")
            class_id = int(fields[0])
            if class_id < 0 or class_id >= len(EXPECTED_CLASSES):
                raise ValueError(f"{label_path}:{line_number} has invalid class id")
            cx, cy, box_width, box_height = map(float, fields[1:])
            if not all(math.isfinite(value) for value in (cx, cy, box_width, box_height)):
                raise ValueError(f"{label_path}:{line_number} has non-finite coordinates")
            truth.append({
                "image_id": image_path.name,
                "label": EXPECTED_CLASSES[class_id],
                "bbox_xyxy": [
                    (cx - box_width / 2) * width,
                    (cy - box_height / 2) * height,
                    (cx + box_width / 2) * width,
                    (cy + box_height / 2) * height,
                ],
            })
    return truth


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze class-specific candidate-search confidence thresholds on validation only"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--inference-floor", type=float, default=0.01)
    parser.add_argument("--maximum-threshold", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    args = parser.parse_args()
    if not 0.0 < args.inference_floor <= args.maximum_threshold < 1.0 or args.step <= 0.0:
        raise SystemExit("invalid threshold scan range")
    if not 0.0 <= args.minimum_recall <= 1.0:
        raise SystemExit("minimum recall must be in [0,1]")

    model_path = args.model.resolve()
    dataset = args.dataset.resolve()
    dataset_report = args.dataset_report.resolve()
    selection_report = args.selection_report.resolve()
    output = args.output.resolve()
    for path in (model_path, dataset, dataset_report, selection_report):
        if not path.is_file():
            raise SystemExit(f"required input does not exist: {path}")
    if output.exists():
        raise SystemExit(f"refusing to overwrite frozen thresholds: {output}")
    selection = json.loads(selection_report.read_text(encoding="utf-8"))
    model_hash = sha256(model_path)
    if (
        selection.get("schema") != "sanitation-candidate-checkpoint-selection/1"
        or selection.get("selection_split") != "val"
        or Path(selection.get("selected_model", "")).resolve() != model_path
        or selection.get("selected_sha256") != model_hash
    ):
        raise ValueError("model is not the validation-selected candidate checkpoint")

    root = dataset.parent
    images_dir = root / "images" / "val"
    labels_dir = root / "labels" / "val"
    images = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError("validation split has no images")
    truth = yolo_truth(images, labels_dir)
    detector = UltralyticsDetector(
        str(model_path), confidence=args.inference_floor, image_size=args.image_size,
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
        print(f"validation inference {index}/{len(images)}: {image_path.name}")

    count = int(math.floor((args.maximum_threshold - args.inference_floor) / args.step + 1e-9))
    thresholds = [round(args.inference_floor + index * args.step, 10) for index in range(count + 1)]
    classes = {}
    for label in EXPECTED_CLASSES:
        curve = []
        for threshold in thresholds:
            result = evaluate_records(
                [row for row in truth if row["label"] == label],
                [
                    row for row in predictions
                    if row["label"] == label and float(row["score"]) >= threshold
                ],
                iou_threshold=0.50,
            )
            curve.append({"threshold": threshold, **result["per_class"][label]})
        selected, constraint_met, reason = select_threshold(
            curve, minimum_recall=args.minimum_recall
        )
        classes[label] = {
            "threshold": selected["threshold"],
            "validation": {key: selected[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "minimum_recall": args.minimum_recall,
            "constraint_met": constraint_met,
            "selection_reason": reason,
            "truth_instances": sum(row["label"] == label for row in truth),
            "prediction_candidates": sum(row["label"] == label for row in predictions),
            "curve": curve,
        }
    report = {
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model": str(model_path),
        "model_sha256": model_hash,
        "dataset_yaml": str(dataset),
        "dataset_yaml_sha256": sha256(dataset),
        "dataset_report": str(dataset_report),
        "dataset_report_sha256": sha256(dataset_report),
        "checkpoint_selection_report": str(selection_report),
        "checkpoint_selection_report_sha256": sha256(selection_report),
        "image_size": args.image_size,
        "validation_images": len(images),
        "inference_floor": args.inference_floor,
        "matching": "greedy score-ordered same-class box IoU >= 0.50",
        "classes": classes,
        "all_recall_constraints_met": all(row["constraint_met"] for row in classes.values()),
        "scope": (
            "Public pLitter candidate-search/bin-obstacle diagnostic only. These thresholds do not "
            "authorize autonomous cleaning and must be regenerated from a final HBM and target-vehicle validation."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "thresholds": {label: row["threshold"] for label, row in classes.items()},
        "validation": {label: row["validation"] for label, row in classes.items()},
        "all_recall_constraints_met": report["all_recall_constraints_met"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
