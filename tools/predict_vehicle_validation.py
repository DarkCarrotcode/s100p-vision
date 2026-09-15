from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.preannotate_vehicle_frames import CATEGORIES, _coco_annotation
from tools.prepare_vehicle_video import sha256_file
from tools.vehicle_inference import (
    SUPPORTED_RUNTIME_BACKENDS,
    SUPPORTED_LEAF_MODEL_PROTOCOLS,
    build_vehicle_detectors,
    vehicle_model_provenance,
)


def select_validation_frames(
    capture: dict[str, Any],
    group_splits: dict[str, str],
    root: Path,
    *,
    verify_files: bool = True,
) -> list[dict[str, Any]]:
    groups = {str(frame.get("capture_group")) for frame in capture.get("frames", [])}
    missing = sorted(groups - set(group_splits))
    if missing:
        raise ValueError(f"capture groups have no split assignment: {missing}")
    if any(split not in {"train", "val", "test"} for split in group_splits.values()):
        raise ValueError("group split values must be train, val or test")
    selected: list[dict[str, Any]] = []
    for frame in capture.get("frames", []):
        if group_splits[str(frame["capture_group"])] != "val":
            continue
        image_path = (root / frame["image"]).resolve()
        if verify_files and (
            not image_path.is_file() or sha256_file(image_path) != frame.get("sha256")
        ):
            raise ValueError(f"validation image is missing or changed: {frame.get('image_id')}")
        selected.append({**frame, "resolved_path": image_path})
    if not selected:
        raise ValueError("group split file contains no validation frames")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run final model artifacts on validation frames at a low score floor"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--litter-model", required=True)
    parser.add_argument("--leaf-model", required=True)
    parser.add_argument("--obstacle-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--litter-floor", type=float, default=0.01)
    parser.add_argument("--leaf-floor", type=float, default=0.01)
    parser.add_argument("--obstacle-floor", type=float, default=0.01)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument(
        "--runtime-backend", choices=SUPPORTED_RUNTIME_BACKENDS, default="ultralytics"
    )
    parser.add_argument(
        "--leaf-model-protocol",
        choices=SUPPORTED_LEAF_MODEL_PROTOCOLS,
        default="yolo-seg",
        help="Select YOLO instance outputs or one background/leaf logits tensor.",
    )
    args = parser.parse_args()

    capture_path = Path(args.capture_manifest).resolve()
    split_path = Path(args.group_splits).resolve()
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if capture.get("schema") != "sanitation-target-capture/1":
        raise SystemExit(f"Unsupported capture manifest schema: {capture.get('schema')}")
    group_splits = json.loads(split_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite validation predictions: {output}")
    semantic_probability_root = output.with_name(
        f"{output.stem}_leaf_probability_u16"
    )
    if (
        args.leaf_model_protocol == "semantic-logits"
        and semantic_probability_root.exists()
    ):
        raise SystemExit(
            f"Refusing to overwrite semantic leaf probabilities: {semantic_probability_root}"
        )
    try:
        frames = select_validation_frames(
            capture, group_splits, capture_path.parent
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    specs = [
        ("litter_search", Path(args.litter_model).resolve(), args.litter_floor, 500),
        ("leaf_coverage", Path(args.leaf_model).resolve(), args.leaf_floor, 500),
        (
            "obstacle_semantic",
            Path(args.obstacle_model).resolve(),
            args.obstacle_floor,
            2000,
        ),
    ]
    for _, path, floor, _ in specs:
        if not path.is_file():
            raise SystemExit(f"model is missing: {path}")
        if not 0.0 <= floor < 1.0:
            raise SystemExit("all inference floors must satisfy 0 <= floor < 1")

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
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1
    if args.leaf_model_protocol == "semantic-logits":
        semantic_probability_root.mkdir(parents=True)
    for numeric_id, frame in enumerate(frames, start=1):
        image_row = {
                "id": numeric_id,
                "source_image_id": frame["image_id"],
                "file_name": frame["image"],
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": frame["capture_group"],
                "sha256": frame["sha256"],
        }
        images.append(image_row)
        for model_name, detector in detectors.items():
            if (
                model_name == "leaf_coverage"
                and args.leaf_model_protocol == "semantic-logits"
            ):
                probability_method = getattr(detector, "predict_probability", None)
                decode_method = getattr(detector, "detections_from_probability", None)
                if not callable(probability_method) or not callable(decode_method):
                    raise SystemExit(
                        "semantic leaf detector lacks dense probability/decode methods"
                    )
                probability = np.asarray(
                    probability_method(str(frame["resolved_path"])), dtype=np.float32
                )
                expected_shape = (int(frame["height"]), int(frame["width"]))
                if probability.shape != expected_shape or not np.all(
                    np.isfinite(probability)
                ):
                    raise SystemExit(
                        f"invalid semantic leaf probability for {frame['image_id']}: "
                        f"{probability.shape}"
                    )
                encoded = np.rint(np.clip(probability, 0.0, 1.0) * 65535.0).astype(
                    np.uint16
                )
                probability_path = semantic_probability_root / f"{numeric_id:06d}.npz"
                np.savez_compressed(probability_path, probability_u16=encoded)
                image_row["leaf_probability"] = {
                    "schema": "sanitation-semantic-probability/1",
                    "path": probability_path.relative_to(output.parent).as_posix(),
                    "sha256": sha256_file(probability_path),
                    "array": "probability_u16",
                    "dtype": "uint16",
                    "shape": list(encoded.shape),
                    "decode": "float32(probability_u16)/65535",
                }
                detections = decode_method(probability)
            else:
                detections = detector.predict(str(frame["resolved_path"]))
            for detection in detections:
                if detection.label not in CATEGORIES:
                    continue
                annotations.append(
                    _coco_annotation(annotation_id, numeric_id, detection, model_name)
                )
                annotation_id += 1

    result = {
        "info": {
            "description": "Low-floor model-only predictions for validation threshold selection",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "split": "val",
            "capture_dataset_fingerprint_sha256": capture[
                "dataset_fingerprint_sha256"
            ],
            "group_splits_sha256": sha256_file(split_path),
            "model_provenance": provenance,
            "semantic_leaf_threshold_selection": (
                {
                    "schema": "sanitation-semantic-probability/1",
                    "storage": "per-image compressed uint16 probability with SHA-256",
                    "policy": "Select the leaf pixel threshold only from these validation sidecars; COCO region scores do not change semantic boundaries.",
                }
                if args.leaf_model_protocol == "semantic-logits"
                else None
            ),
            "ground_truth": False,
            "execution_policy": (
                "No validation truth or frozen test frames were read during inference. "
                "All three final model artifacts ran on every validation frame."
            ),
        },
        "categories": [
            {"id": identifier, "name": name, "supercategory": "sanitation"}
            for name, identifier in CATEGORIES.items()
        ],
        "images": images,
        "annotations": annotations,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "images": len(images),
                "annotations": len(annotations),
                "models": provenance,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
