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


def _read_yolo_boxes(path: Path, width: int, height: int) -> list[Detection]:
    detections: list[Detection] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"YOLO label line {line_number} must contain five fields")
        class_id = int(fields[0])
        cx, cy, box_width, box_height = (float(value) for value in fields[1:])
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, box_width, box_height)):
            raise ValueError(f"YOLO label line {line_number} is outside normalized bounds")
        x1 = (cx - box_width / 2.0) * width
        y1 = (cy - box_height / 2.0) * height
        x2 = (cx + box_width / 2.0) * width
        y2 = (cy + box_height / 2.0) * height
        detections.append(Detection(f"class_{class_id}", 1.0, (x1, y1, x2, y2)))
    return detections


def run_audit(
    image_path: Path,
    labels_path: Path,
    polygon_path: Path,
    output_dir: Path,
    *,
    minimum_fraction: float = 0.80,
) -> dict:
    image_path = image_path.resolve()
    labels_path = labels_path.resolve()
    polygon_path = polygon_path.resolve()
    specification = json.loads(polygon_path.read_text(encoding="utf-8"))
    if specification.get("schema") != "sanitation-manual-surface-polygons/1":
        raise ValueError("polygon JSON schema must be sanitation-manual-surface-polygons/1")
    if specification.get("image_sha256") != _sha256(image_path):
        raise ValueError("manual polygon image SHA-256 does not match the input image")
    polygons = specification.get("traversable_polygons")
    if not isinstance(polygons, list) or not polygons:
        raise ValueError("manual polygon JSON requires traversable_polygons")
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    mask_image = Image.new("L", image.size, 0)
    mask_draw = ImageDraw.Draw(mask_image)
    for polygon in polygons:
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError("every traversable polygon requires at least three points")
        points = [(float(point[0]), float(point[1])) for point in polygon]
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
            raise ValueError("traversable polygon lies outside the image")
        mask_draw.polygon(points, fill=255)
    mask = np.asarray(mask_image, dtype=np.uint8).astype(bool)
    detections = _read_yolo_boxes(labels_path, width, height)
    camera = CameraModel(
        width, height, float(width), float(width), width / 2.0, height / 2.0,
        1.0, 25.0, 15.0,
    )
    rows = []
    for detection in detections:
        result = evaluate_litter_surface_support(
            detection,
            mask,
            camera,
            ground_surface_classes=set(),
            minimum_fraction=minimum_fraction,
        )
        rows.append({**detection.to_dict(), "surface_gate": result.to_dict()})

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / "traversable_mask.png"
    mask_image.save(mask_path)
    overlay = image.copy()
    tint = Image.new("RGB", image.size, (0, 220, 120))
    overlay = Image.composite(Image.blend(image, tint, 0.35), image, mask_image)
    draw = ImageDraw.Draw(overlay)
    for row in rows:
        passed = row["surface_gate"]["passed"]
        draw.rectangle(row["bbox_xyxy"], outline=(0, 255, 80) if passed else (255, 40, 40), width=4)
    overlay_path = output_dir / "surface_gate_overlay.jpg"
    overlay.save(overlay_path, quality=94)
    report = {
        "schema": "sanitation-traversable-surface-audit/1",
        "evidence_scope": "public_diagnostic",
        "qualified_for_target_vehicle": False,
        "policy": (
            "Manual public-road polygon diagnostic only; it demonstrates the runtime gate "
            "but cannot qualify a target-vehicle surface model or camera."
        ),
        "minimum_fraction": minimum_fraction,
        "image": str(image_path),
        "image_sha256": _sha256(image_path),
        "labels": str(labels_path),
        "labels_sha256": _sha256(labels_path),
        "polygon_specification": str(polygon_path),
        "polygon_specification_sha256": _sha256(polygon_path),
        "image_size": [width, height],
        "traversable_pixels": int(np.count_nonzero(mask)),
        "traversable_fraction": float(np.count_nonzero(mask) / mask.size),
        "detections": rows,
        "summary": {
            "detections": len(rows),
            "passed": sum(bool(row["surface_gate"]["passed"]) for row in rows),
            "rejected": sum(not bool(row["surface_gate"]["passed"]) for row in rows),
        },
        "artifacts": {
            "mask": {"path": str(mask_path.resolve()), "sha256": _sha256(mask_path)},
            "overlay": {"path": str(overlay_path.resolve()), "sha256": _sha256(overlay_path)},
        },
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit litter/leaf boxes against a hash-bound manual traversable polygon"
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--labels", required=True, help="YOLO detection label text")
    parser.add_argument("--polygon", required=True, help="Manual polygon JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-fraction", type=float, default=0.80)
    args = parser.parse_args()
    report = run_audit(
        Path(args.image), Path(args.labels), Path(args.polygon), Path(args.output),
        minimum_fraction=args.minimum_fraction,
    )
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
