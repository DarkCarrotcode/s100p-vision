from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.evaluation import evaluate_records


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_ground_truth(images_dir: Path, labels_dir: Path) -> list[dict]:
    records: list[dict] = []
    for image_path in sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        with Image.open(image_path) as image:
            width, height = image.size
        label_path = labels_dir / f"{image_path.stem}.txt"
        for line in label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []:
            values = [float(value) for value in line.split()]
            if len(values) != 5:
                continue
            _, cx, cy, box_w, box_h = values
            records.append({
                "image_id": image_path.stem,
                "label": "litter",
                "bbox_xyxy": [
                    (cx - box_w / 2.0) * width,
                    (cy - box_h / 2.0) * height,
                    (cx + box_w / 2.0) * width,
                    (cy + box_h / 2.0) * height,
                ],
            })
    return records


def predict(
    detector: UltralyticsDetector, images_dir: Path, prediction_label: str | None = None,
) -> list[dict]:
    records: list[dict] = []
    for image_path in sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        for item in detector.predict(str(image_path)):
            if prediction_label is not None and item.label != prediction_label:
                continue
            records.append({
                "image_id": image_path.stem,
                "label": item.label,
                "score": item.score,
                "bbox_xyxy": list(item.bbox_xyxy),
            })
    return records


def evaluate_threshold(ground_truth: list[dict], predictions: list[dict], confidence: float, iou: float) -> dict:
    selected = [item for item in predictions if float(item["score"]) >= confidence]
    return evaluate_records(ground_truth, selected, iou_threshold=iou)["micro"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a confidence threshold on val, then freeze it for test")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--min-confidence", type=float, default=0.01)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument(
        "--prediction-label",
        help="For a multi-task model, evaluate only this normalized class label (for example litter)",
    )
    args = parser.parse_args()

    root = Path(args.dataset_root).resolve()
    detector = UltralyticsDetector(
        args.model,
        confidence=args.min_confidence,
        iou=args.nms_iou,
        image_size=args.image_size,
    )
    val_truth = read_ground_truth(root / "images" / "val", root / "labels" / "val")
    val_predictions = predict(detector, root / "images" / "val", args.prediction_label)
    curve = []
    for index in range(1, 96):
        threshold = index / 100.0
        metrics = evaluate_threshold(val_truth, val_predictions, threshold, args.iou)
        curve.append({"confidence": threshold, **metrics})
    eligible = [item for item in curve if item["recall"] >= args.target_recall]
    if eligible:
        selected = max(eligible, key=lambda item: (item["precision"], item["f1"], item["confidence"]))
        rule = f"highest precision with validation recall >= {args.target_recall:.2f}"
    else:
        selected = max(curve, key=lambda item: (item["f1"], item["recall"], item["precision"]))
        rule = "maximum validation F1 because target recall was not attainable"

    test_truth = read_ground_truth(root / "images" / "test", root / "labels" / "test")
    test_predictions = predict(detector, root / "images" / "test", args.prediction_label)
    test_metrics = evaluate_threshold(test_truth, test_predictions, float(selected["confidence"]), args.iou)
    model_path = Path(args.model).resolve()
    dataset_report = root / "report.json"
    payload = {
        "model": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset_root": str(root),
        "dataset_report_sha256": (
            hashlib.sha256(dataset_report.read_bytes()).hexdigest()
            if dataset_report.is_file() else None
        ),
        "iou": args.iou,
        "prediction_label_filter": args.prediction_label,
        "selection_rule": rule,
        "selected_confidence": selected["confidence"],
        "validation": selected,
        "test": test_metrics,
        "validation_ground_truth": len(val_truth),
        "test_ground_truth": len(test_truth),
        "warning": (
            "Threshold was selected only on validation. Test is a separated public-data estimate, "
            "not a target-vehicle acceptance result."
        ),
        "curve": curve,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "curve"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
