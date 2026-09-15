from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.geometry import CameraModel
from tools.evaluate_temporal_detection import sha256_file


def load_exclusion(path: Path) -> tuple[int, int, tuple[tuple[tuple[float, float], ...], ...], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "sanitation-fixed-camera-exclusion/1":
        raise ValueError("unsupported camera exclusion schema")
    width = int(payload["image_width"])
    height = int(payload["image_height"])
    polygons = tuple(
        tuple((float(point[0]), float(point[1])) for point in polygon)
        for polygon in payload.get("excluded_image_polygons", [])
    )
    # Reuse the production CameraModel geometry validator without inventing
    # intrinsics that participate in this image-only diagnostic.
    CameraModel(
        width=width, height=height, fx=1.0, fy=1.0,
        cx=width / 2.0, cy=height / 2.0,
        camera_height_m=1.0, pitch_down_deg=20.0,
        excluded_image_polygons=polygons,
    ).validate()
    if not polygons:
        raise ValueError("at least one excluded image polygon is required")
    return width, height, polygons, payload


def classify_contact_points(
    camera: CameraModel, points: list[tuple[float, float]],
) -> str:
    if not points:
        raise ValueError("at least one contact point is required")
    excluded = sum(camera.is_pixel_excluded(*point) for point in points)
    if excluded == 0:
        return "unexcluded"
    if excluded == len(points):
        return "fully_excluded"
    return "partially_excluded"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit fixed camera self-occlusion polygons against model detections. "
            "Fully excluded contact bands are removed before mapping."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    args = parser.parse_args()
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")

    model_path = Path(args.model).resolve()
    config_path = Path(args.config).resolve()
    width, height, polygons, config_payload = load_exclusion(config_path)
    camera = CameraModel(
        width=width, height=height, fx=1.0, fy=1.0,
        cx=width / 2.0, cy=height / 2.0,
        camera_height_m=1.0, pitch_down_deg=20.0,
        excluded_image_polygons=polygons,
    )
    image_paths = [Path(value).resolve() for value in args.image]
    if len({str(path).lower() for path in image_paths}) != len(image_paths):
        raise ValueError("duplicate input image")
    for image_path in image_paths:
        with Image.open(image_path) as image:
            if image.size != (width, height):
                raise ValueError(
                    f"image {image_path} has size {image.size}, expected {(width, height)}"
                )

    detector = UltralyticsDetector(
        str(model_path), confidence=args.confidence,
        iou=args.nms_iou, image_size=args.image_size,
    )
    records = []
    totals = {"detections": 0, "fully_excluded": 0, "partially_excluded": 0, "unexcluded": 0}
    per_label: dict[str, dict[str, int]] = {}
    for image_path in image_paths:
        detections = detector.predict(str(image_path))
        image_records = []
        for detection in detections:
            points = [(float(u), float(v)) for u, v in detection.contact_band_pixels()]
            disposition = classify_contact_points(camera, points)
            totals["detections"] += 1
            totals[disposition] += 1
            label_counts = per_label.setdefault(
                detection.label,
                {"detections": 0, "fully_excluded": 0, "partially_excluded": 0, "unexcluded": 0},
            )
            label_counts["detections"] += 1
            label_counts[disposition] += 1
            image_records.append({
                **detection.to_dict(),
                "contact_band_pixels": [list(point) for point in points],
                "exclusion_disposition": disposition,
                "accepted_for_mapping_after_exclusion": disposition != "fully_excluded",
            })
        records.append({
            "image": str(image_path),
            "image_sha256": sha256_file(image_path),
            "detections": image_records,
        })

    payload = {
        "schema": "sanitation-fixed-camera-exclusion-audit/1",
        "scope": config_payload["scope"],
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "confidence": args.confidence,
        "image_size": args.image_size,
        "nms_iou": args.nms_iou,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "totals": totals,
        "per_label": per_label,
        "records": records,
        "qualified_for_target_vehicle": False,
        "interpretation": (
            "The exclusion polygon removes fixed self-vehicle image regions before ground projection. "
            "It does not prove obstacle recall, traversability, or target-camera calibration."
        ),
    }
    payload["audit_id"] = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output), "audit_id": payload["audit_id"],
        "totals": totals, "per_label": per_label,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
