from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable

from PIL import Image

from .backends.s100p_hbm_backend import S100PHbmBackend
from .coco_obstacles import (
    COCO80_INTERNAL_NAMES,
    COCODynamicObstacleBackend,
    dynamic_source_classes,
)
from .hbm_dataset_evaluation import (
    IMAGE_SUFFIXES,
    bbox_iou,
    directory_manifest,
    sha256_file,
    _timing_summary,
)
from .hbm_obstacle_dataset_evaluation import read_yolo_polygons


REPORT_SCHEMA = "cleaner.vision-s100p-coco-dynamic-obstacle-evaluation/1.0"
PREDICTION_SCHEMA = "cleaner.vision-s100p-coco-dynamic-obstacle-predictions/1.0"
DEFAULT_THRESHOLDS = (
    0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10,
    0.125, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50,
)


def _match_dynamic_boxes(
    truth: Iterable[dict[str, Any]],
    predictions: Iterable[dict[str, Any]],
    *,
    threshold: float,
    iou_threshold: float = 0.5,
) -> tuple[int, int, int]:
    dynamic_truth = [row for row in truth if row["class_id"] == 1]
    selected = sorted(
        (row for row in predictions if row["score"] >= threshold),
        key=lambda row: row["score"],
        reverse=True,
    )
    matched: set[int] = set()
    true_positive = false_positive = 0
    for prediction in selected:
        candidates = [
            (bbox_iou(prediction["bbox"], row["bbox"]), index)
            for index, row in enumerate(dynamic_truth)
            if index not in matched
        ]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        if best_iou >= iou_threshold:
            true_positive += 1
            matched.add(best_index)
        else:
            false_positive += 1
    return true_positive, false_positive, len(dynamic_truth) - true_positive


def _prf(true_positive: int, false_positive: int, false_negative: int) -> dict[str, Any]:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_thresholds(
    records: Iterable[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    materialized = list(records)
    rows = []
    for threshold in thresholds:
        if not math.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("thresholds must be finite and in (0, 1)")
        counts = [0, 0, 0]
        for truth, predictions in materialized:
            matched = _match_dynamic_boxes(
                truth, predictions, threshold=float(threshold), iou_threshold=0.5
            )
            for index, value in enumerate(matched):
                counts[index] += value
        rows.append({"threshold": float(threshold), **_prf(*counts)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the COCO dynamic-obstacle HBM on ROADWork dynamic boxes"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--inference-floor", type=float, default=0.01)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--letterbox-pad-value", type=int, default=114)
    parser.add_argument("--expected-image-manifest-sha256")
    parser.add_argument("--expected-label-manifest-sha256")
    parser.add_argument("--progress-every", type=int, default=16)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    predictions_output = Path(args.predictions_output).resolve()
    if output.exists() or predictions_output.exists():
        raise SystemExit("refusing to overwrite an existing evaluation artifact")
    if not 0.0 < args.inference_floor < 1.0:
        raise SystemExit("inference floor must be in (0, 1)")

    root = Path(args.dataset_root).resolve()
    image_dir = root / "images" / args.split
    label_dir = root / "labels" / args.split
    images = sorted(
        [path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES],
        key=lambda path: path.name,
    )
    labels = sorted(label_dir.glob("*.txt"), key=lambda path: path.name)
    if not images or {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError("image and label stems must match exactly")
    image_manifest = directory_manifest(image_dir, images)
    label_manifest = directory_manifest(label_dir, labels)
    if (
        args.expected_image_manifest_sha256
        and image_manifest["manifest_sha256"] != args.expected_image_manifest_sha256
    ):
        raise ValueError("image manifest mismatch")
    if (
        args.expected_label_manifest_sha256
        and label_manifest["manifest_sha256"] != args.expected_label_manifest_sha256
    ):
        raise ValueError("label manifest mismatch")

    raw_backend = S100PHbmBackend(
        args.model,
        class_names=COCO80_INTERNAL_NAMES,
        confidence=args.inference_floor,
        nms_iou=args.nms_iou,
        segmentation=False,
        letterbox_pad_value=args.letterbox_pad_value,
    )
    backend = COCODynamicObstacleBackend(raw_backend)
    timings = {name: [] for name in ("preprocess", "inference", "postprocess", "total")}
    evaluation_rows: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    prediction_records = []
    predicted_by_class = {name: 0 for name in backend.class_table.values()}
    started_ns = time.perf_counter_ns()
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as image:
            width, height = image.size
        truth = read_yolo_polygons(
            label_dir / f"{image_path.stem}.txt", width=width, height=height
        )
        detections, timing = backend.predict(image_path)
        predictions = [
            {
                "class_id": item.class_id,
                "class_name": item.class_name,
                "score": float(item.score),
                "bbox": tuple(float(value) for value in item.bbox_xyxy_px),
            }
            for item in detections
        ]
        for row in predictions:
            predicted_by_class[row["class_name"]] += 1
        evaluation_rows.append((truth, predictions))
        for stage in timings:
            timings[stage].append(float(timing[stage]))
        prediction_records.append({
            "schema": PREDICTION_SCHEMA,
            "image_id": image_path.name,
            "image_sha256": sha256_file(image_path),
            "width": width,
            "height": height,
            "dynamic_ground_truth_count": sum(row["class_id"] == 1 for row in truth),
            "predictions": [
                {
                    "class_id": row["class_id"],
                    "class_name": row["class_name"],
                    "score": row["score"],
                    "bbox_xyxy": list(row["bbox"]),
                }
                for row in predictions
            ],
        })
        if args.progress_every > 0 and (index % args.progress_every == 0 or index == len(images)):
            print(f"COCO dynamic HBM evaluation {index}/{len(images)}: {image_path.name}", flush=True)

    threshold_rows = evaluate_thresholds(evaluation_rows)
    best_f1 = max(threshold_rows, key=lambda row: (row["f1"], row["recall"], row["precision"]))
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_predictions = predictions_output.with_suffix(predictions_output.suffix + ".tmp")
    with temporary_predictions.open("w", encoding="utf-8", newline="\n") as stream:
        for record in prediction_records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary_predictions.replace(predictions_output)

    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": (
            "Public ROADWork validation diagnostic only; class-agnostic matching against "
            "dynamic-obstacle boxes, not an independent test or collision-safety qualification"
        ),
        "dataset": {
            "root": str(root),
            "split": args.split,
            "images": image_manifest,
            "labels": label_manifest,
        },
        "model": {
            "name": raw_backend.model_info.name,
            "sha256": raw_backend.model_info.sha256,
            "runtime_contract": raw_backend._detector.runtime_contract(),
            "source_family": "Ultralytics YOLO11n COCO80",
            "source_license_notice": "AGPL-3.0; commercial distribution requires separate review/license",
        },
        "class_collapse": dynamic_source_classes(),
        "inference_floor": args.inference_floor,
        "iou_threshold": 0.5,
        "threshold_sweep": threshold_rows,
        "best_validation_f1": best_f1,
        "prediction_count_at_inference_floor_by_class": predicted_by_class,
        "timing_ms": {stage: _timing_summary(values) for stage, values in timings.items()},
        "elapsed_ms": elapsed_ms,
        "effective_fps": len(images) * 1000.0 / elapsed_ms,
        "predictions": {
            "path": str(predictions_output),
            "sha256": sha256_file(predictions_output),
            "bytes": predictions_output.stat().st_size,
        },
        "minimum_temporal_confirmations": 2,
        "independent_collision_sensor_required": True,
        "target_camera_qualified": False,
        "deployment_eligible": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": "completed",
        "best_validation_f1": best_f1,
        "effective_fps": report["effective_fps"],
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
