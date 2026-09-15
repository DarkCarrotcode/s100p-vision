from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from tools.preannotate_vehicle_frames import CATEGORIES, _coco_annotation
from tools.prepare_vehicle_video import sha256_file
from tools.vehicle_inference import (
    SUPPORTED_RUNTIME_BACKENDS,
    SUPPORTED_LEAF_MODEL_PROTOCOLS,
    assert_frozen_models_match,
    build_vehicle_detectors,
    vehicle_model_provenance,
)


def select_frozen_frames(
    capture: dict[str, Any],
    frozen_test: dict[str, Any],
    root: Path,
    *,
    verify_files: bool = True,
) -> list[dict[str, Any]]:
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if frozen_test.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("frozen_test fingerprint does not match capture manifest")
    frames = {str(row["image_id"]): row for row in capture.get("frames", [])}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for frozen in frozen_test.get("frames", []):
        image_id = str(frozen.get("image_id"))
        if image_id in seen:
            raise ValueError(f"duplicate frozen test image: {image_id}")
        seen.add(image_id)
        frame = frames.get(image_id)
        if frame is None:
            raise ValueError(f"frozen test image is absent from capture manifest: {image_id}")
        if frozen.get("image_sha256") != frame.get("sha256"):
            raise ValueError(f"frozen test image hash differs from capture manifest: {image_id}")
        image_path = (root / frame["image"]).resolve()
        if verify_files and (not image_path.is_file() or sha256_file(image_path) != frame.get("sha256")):
            raise ValueError(f"frozen test image is missing or changed: {image_id}")
        selected.append({**frame, "resolved_path": image_path})
    if not selected:
        raise ValueError("frozen_test contains no frames")
    return selected


def load_thresholds(path: Path) -> tuple[dict[str, Any], dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "sanitation-frozen-thresholds/1":
        raise ValueError("threshold file has an unsupported schema")
    values = payload.get("classes", payload.get("thresholds", {}))
    thresholds = {str(name): float(value) for name, value in values.items()}
    if set(thresholds) != set(CATEGORIES):
        raise ValueError(f"thresholds must contain exactly {tuple(CATEGORIES)}")
    if str(payload.get("selection_split", "")).lower() not in {"val", "validation"}:
        raise ValueError("threshold file must declare selection_split=val; never select thresholds on frozen test")
    if any(not 0.0 <= value <= 1.0 for value in thresholds.values()):
        raise ValueError("threshold values must be between zero and one")
    constraints = payload.get("constraints_met")
    if not isinstance(constraints, dict) or set(constraints) != set(CATEGORIES):
        raise ValueError("threshold file lacks complete validation constraints")
    failed = sorted(label for label, passed in constraints.items() if passed is not True)
    if failed:
        raise ValueError(f"validation recall constraint is unmet for: {failed}")
    validation_frames = payload.get("validation_frames")
    if not isinstance(validation_frames, int) or validation_frames <= 0:
        raise ValueError("threshold file lacks a positive validation frame count")
    return payload, thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run three frozen models on a sealed target-vehicle test set")
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--frozen-test", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--litter-model", required=True)
    parser.add_argument("--leaf-model", required=True)
    parser.add_argument("--obstacle-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument(
        "--runtime-backend", choices=SUPPORTED_RUNTIME_BACKENDS, default="ultralytics"
    )
    parser.add_argument(
        "--leaf-model-protocol",
        choices=SUPPORTED_LEAF_MODEL_PROTOCOLS,
        default="yolo-seg",
    )
    args = parser.parse_args()

    capture_path = Path(args.capture_manifest).resolve()
    frozen_path = Path(args.frozen_test).resolve()
    threshold_path = Path(args.thresholds).resolve()
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    threshold_payload, thresholds = load_thresholds(threshold_path)
    if threshold_payload.get("dataset_fingerprint_sha256") != capture.get("dataset_fingerprint_sha256"):
        raise SystemExit("threshold file fingerprint does not match capture manifest")
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite frozen-test predictions: {output}")

    model_specs = {
        "litter_search": (Path(args.litter_model).resolve(), thresholds["litter"], 500),
        "leaf_coverage": (Path(args.leaf_model).resolve(), thresholds["leaf"], 500),
        "obstacle_semantic": (
            Path(args.obstacle_model).resolve(),
            min(thresholds["static_obstacle"], thresholds["dynamic_obstacle"]),
            2000,
        ),
    }
    for path, _, _ in model_specs.values():
        if not path.is_file():
            raise SystemExit(f"model is missing: {path}")
    specs = [
        (name, path, confidence, max_detections)
        for name, (path, confidence, max_detections) in model_specs.items()
    ]
    provenance = vehicle_model_provenance(
        specs,
        runtime_backend=args.runtime_backend,
        leaf_model_protocol=args.leaf_model_protocol,
    )
    try:
        assert_frozen_models_match(threshold_payload, provenance)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    detectors = build_vehicle_detectors(
        specs,
        runtime_backend=args.runtime_backend,
        nms_iou=args.nms_iou,
        image_size=args.image_size,
        leaf_model_protocol=args.leaf_model_protocol,
    )
    provenance = vehicle_model_provenance(
        specs,
        runtime_backend=args.runtime_backend,
        detectors=detectors,
        leaf_model_protocol=args.leaf_model_protocol,
    )
    try:
        assert_frozen_models_match(
            threshold_payload,
            provenance,
            require_runtime_contract=args.runtime_backend == "s100p-hbm",
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    frames = select_frozen_frames(capture, frozen, capture_path.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1
    for numeric_id, frame in enumerate(frames, start=1):
        images.append(
            {
                "id": numeric_id,
                "source_image_id": frame["image_id"],
                "file_name": frame["image"],
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": frame["capture_group"],
                "sha256": frame["sha256"],
            }
        )
        for model_name, detector in detectors.items():
            for detection in detector.predict(str(frame["resolved_path"])):
                if detection.label not in CATEGORIES:
                    continue
                if detection.score < thresholds[detection.label]:
                    continue
                annotations.append(_coco_annotation(annotation_id, numeric_id, detection, model_name))
                annotation_id += 1
    result = {
        "info": {
            "description": "Model-only predictions for a sealed target-vehicle test set; no truth was read during inference",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture_dataset_fingerprint_sha256": capture["dataset_fingerprint_sha256"],
            "frozen_test_sha256": sha256_file(frozen_path),
            "thresholds_sha256": sha256_file(threshold_path),
            "thresholds": thresholds,
            "model_provenance": provenance,
            "execution_policy": "All three models evaluated on every frozen frame to measure model ceiling; deployed cascade timing is measured separately.",
        },
        "categories": [
            {"id": identifier, "name": name, "supercategory": "sanitation"}
            for name, identifier in CATEGORIES.items()
        ],
        "images": images,
        "annotations": annotations,
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "images": len(images), "annotations": len(annotations), "models": provenance}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
