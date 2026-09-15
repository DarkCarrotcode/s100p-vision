from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.geometry import CameraModel
from sanitation_vision.surface_gate import evaluate_litter_surface_support
from sanitation_vision.types import Detection


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boxes(path: Path, width: int, height: int) -> list[Detection]:
    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"YOLO label line {line_number} must have five fields")
        class_id = int(fields[0])
        cx, cy, box_width, box_height = map(float, fields[1:])
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, box_width, box_height)):
            raise ValueError(f"YOLO label line {line_number} is outside [0,1]")
        result.append(Detection(
            f"class_{class_id}",
            1.0,
            (
                (cx - box_width / 2) * width,
                (cy - box_height / 2) * height,
                (cx + box_width / 2) * width,
                (cy + box_height / 2) * height,
            ),
        ))
    return result


def _metrics(prediction: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(np.count_nonzero(~prediction & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "nontraversable_recall": tn / (tn + fp) if tn + fp else 0.0,
    }


def run_audit(
    image_path: Path,
    labels_path: Path,
    prediction_path: Path,
    manual_specification_path: Path,
    output_dir: Path,
    *,
    minimum_fraction: float = 0.80,
) -> dict:
    paths = [
        image_path.resolve(), labels_path.resolve(), prediction_path.resolve(),
        manual_specification_path.resolve(),
    ]
    image_path, labels_path, prediction_path, manual_specification_path = paths
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    specification = json.loads(manual_specification_path.read_text(encoding="utf-8"))
    if specification.get("schema") != "sanitation-manual-surface-polygons/1":
        raise ValueError("manual surface specification schema is invalid")
    if specification.get("image_sha256") != _sha256(image_path):
        raise ValueError("manual surface specification is bound to another image")
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    width, height = image.size
    with Image.open(prediction_path) as handle:
        if handle.mode not in {"1", "L"} or handle.size != image.size:
            raise ValueError("predicted mask must be same-size 1-bit/grayscale PNG")
        predicted_values = np.asarray(handle.convert("L"), dtype=np.uint8)
    if not np.all(np.isin(np.unique(predicted_values), (0, 255))):
        raise ValueError("predicted mask must contain only 0 and 255")
    prediction = predicted_values.astype(bool)

    manual_image = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(manual_image)
    polygons = specification.get("traversable_polygons")
    if not isinstance(polygons, list) or not polygons:
        raise ValueError("manual surface specification has no traversable polygon")
    for polygon in polygons:
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError("manual traversable polygon needs at least three points")
        draw.polygon([tuple(map(float, point)) for point in polygon], fill=255)
    truth = np.asarray(manual_image, dtype=np.uint8).astype(bool)

    camera = CameraModel(
        width, height, float(width), float(width), width / 2, height / 2,
        1.0, 25.0, 15.0,
    )
    detections = []
    for detection in _boxes(labels_path, width, height):
        gate = evaluate_litter_surface_support(
            detection,
            prediction,
            camera,
            ground_surface_classes=set(),
            minimum_fraction=minimum_fraction,
        )
        detections.append({**detection.to_dict(), "surface_gate": gate.to_dict()})

    visualization = np.asarray(image).copy()
    overlay = visualization.copy()
    overlay[prediction & truth] = (20, 220, 80)
    overlay[prediction & ~truth] = (255, 150, 20)
    overlay[~prediction & truth] = (30, 120, 255)
    visualization = (0.52 * visualization + 0.48 * overlay).astype(np.uint8)
    rendered = Image.fromarray(visualization)
    rendered_draw = ImageDraw.Draw(rendered)
    for row in detections:
        passed = bool(row["surface_gate"]["passed"])
        rendered_draw.rectangle(
            row["bbox_xyxy"], outline=(0, 255, 80) if passed else (255, 30, 30), width=4
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manual_path = output_dir / "manual_traversable.png"
    overlay_path = output_dir / "comparison_overlay.jpg"
    manual_image.save(manual_path)
    rendered.save(overlay_path, quality=94)
    report = {
        "schema": "sanitation-predicted-surface-cross-domain-audit/1",
        "evidence_scope": "public_single_frame_cross_domain_diagnostic",
        "qualified_for_target_vehicle": False,
        "minimum_litter_traversable_fraction": minimum_fraction,
        "image": {"path": str(image_path), "sha256": _sha256(image_path)},
        "labels": {"path": str(labels_path), "sha256": _sha256(labels_path)},
        "predicted_mask": {
            "path": str(prediction_path),
            "sha256": _sha256(prediction_path),
            "traversable_pixels": int(np.count_nonzero(prediction)),
            "traversable_fraction": float(np.count_nonzero(prediction) / prediction.size),
        },
        "manual_specification": {
            "path": str(manual_specification_path),
            "sha256": _sha256(manual_specification_path),
        },
        "surface_metrics": _metrics(prediction, truth),
        "detections": detections,
        "summary": {
            "ground_truth_litter_boxes": len(detections),
            "surface_gate_passed": sum(row["surface_gate"]["passed"] for row in detections),
            "surface_gate_rejected": sum(not row["surface_gate"]["passed"] for row in detections),
        },
        "artifacts": {
            "manual_mask": {"path": str(manual_path), "sha256": _sha256(manual_path)},
            "comparison_overlay": {"path": str(overlay_path), "sha256": _sha256(overlay_path)},
        },
        "legend": {
            "green": "predicted traversable and manual traversable",
            "orange": "predicted traversable but manual nontraversable",
            "blue": "manual traversable missed by prediction",
            "red_box": "litter rejected by surface gate",
        },
        "limitations": [
            "One manually outlined public dashcam frame is not an independent target-vehicle test set.",
            "The manual polygon is coarse and does not provide centimetre-accurate boundaries.",
            "This diagnostic cannot qualify collision avoidance or target-vehicle motion.",
        ],
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit an automatic surface mask against a manual public-frame polygon")
    parser.add_argument("--image", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--predicted-mask", required=True)
    parser.add_argument("--manual-polygon", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-fraction", type=float, default=0.80)
    args = parser.parse_args()
    report = run_audit(
        Path(args.image), Path(args.labels), Path(args.predicted_mask),
        Path(args.manual_polygon), Path(args.output),
        minimum_fraction=args.minimum_fraction,
    )
    report_path = Path(args.output).resolve() / "report.json"
    print(json.dumps({
        "surface_metrics": report["surface_metrics"],
        "summary": report["summary"],
        "report": str(report_path),
        "report_sha256": _sha256(report_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
