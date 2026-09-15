from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

from PIL import Image, ImageDraw

from .backends.s100p_hbm_backend import S100PHbmBackend
from .hbm_dataset_evaluation import (
    IMAGE_SUFFIXES,
    bbox_iou,
    directory_manifest,
    sha256_file,
    _timing_summary,
)


REPORT_SCHEMA = "cleaner.vision-s100p-obstacle-hbm-dataset-evaluation/1.0"
PREDICTION_SCHEMA = "cleaner.vision-s100p-obstacle-hbm-predictions/1.0"
CLASSES = ("static_obstacle", "dynamic_obstacle")


def read_yolo_polygons(
    path: Path, *, width: int, height: int
) -> list[dict[str, Any]]:
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) < 7 or len(fields) % 2 != 1:
            raise ValueError(f"{path}:{line_number}: invalid YOLO polygon")
        class_id = int(fields[0])
        if class_id not in (0, 1):
            raise ValueError(f"{path}:{line_number}: invalid obstacle class")
        values = [float(value) for value in fields[1:]]
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{path}:{line_number}: invalid normalized point")
        polygon = tuple(
            (values[index] * width, values[index + 1] * height)
            for index in range(0, len(values), 2)
        )
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            raise ValueError(f"{path}:{line_number}: degenerate polygon")
        rows.append({"class_id": class_id, "bbox": bbox, "polygon": polygon})
    return rows


def _raster_mask(
    polygon: tuple[tuple[float, float], ...],
    *,
    source_width: int,
    source_height: int,
    maximum_side: int = 320,
):
    import numpy as np

    scale = min(1.0, maximum_side / max(source_width, source_height))
    target_width = max(1, int(round(source_width * scale)))
    target_height = max(1, int(round(source_height * scale)))
    mask = Image.new("1", (target_width, target_height), 0)
    ImageDraw.Draw(mask).polygon(
        [(point[0] * scale, point[1] * scale) for point in polygon], fill=1
    )
    return np.asarray(mask, dtype=bool)


def polygon_iou(
    first: tuple[tuple[float, float], ...],
    second: tuple[tuple[float, float], ...],
    *,
    width: int,
    height: int,
) -> float:
    import numpy as np

    a = _raster_mask(first, source_width=width, source_height=height)
    b = _raster_mask(second, source_width=width, source_height=height)
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def match_instances(
    truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    class_id: int,
    score_threshold: float,
    iou_threshold: float,
    width: int,
    height: int,
    metric: str,
) -> tuple[int, int, int]:
    gt = [row for row in truth if row["class_id"] == class_id]
    pred = sorted(
        (
            row for row in predictions
            if row["class_id"] == class_id and row["score"] >= score_threshold
        ),
        key=lambda row: row["score"], reverse=True,
    )
    matched: set[int] = set()
    tp = fp = 0
    for prediction in pred:
        scores = []
        for index, item in enumerate(gt):
            if index in matched:
                continue
            score = (
                bbox_iou(prediction["bbox"], item["bbox"])
                if metric == "bbox"
                else polygon_iou(
                    prediction["polygon"], item["polygon"], width=width, height=height
                )
            )
            scores.append((score, index))
        best, index = max(scores, default=(0.0, -1))
        if best >= iou_threshold:
            tp += 1
            matched.add(index)
        else:
            fp += 1
    return tp, fp, len(gt) - tp


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--inference-floor", type=float, default=0.01)
    parser.add_argument("--static-threshold", type=float, default=0.23)
    parser.add_argument("--dynamic-threshold", type=float, default=0.32)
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
    thresholds = {0: args.static_threshold, 1: args.dynamic_threshold}
    if any(not 0.0 < value < 1.0 for value in thresholds.values()):
        raise SystemExit("class thresholds must be in (0, 1)")
    root = Path(args.dataset_root).resolve()
    image_dir, label_dir = root / "images" / args.split, root / "labels" / args.split
    images = sorted(
        [path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES],
        key=lambda path: path.name,
    )
    labels = sorted(label_dir.glob("*.txt"), key=lambda path: path.name)
    if not images or {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError("image and label stems must match exactly")
    image_manifest = directory_manifest(image_dir, images)
    label_manifest = directory_manifest(label_dir, labels)
    if args.expected_image_manifest_sha256 and image_manifest["manifest_sha256"] != args.expected_image_manifest_sha256:
        raise ValueError("image manifest mismatch")
    if args.expected_label_manifest_sha256 and label_manifest["manifest_sha256"] != args.expected_label_manifest_sha256:
        raise ValueError("label manifest mismatch")
    backend = S100PHbmBackend(
        args.model, class_names=CLASSES, confidence=args.inference_floor,
        nms_iou=args.nms_iou, segmentation=True,
        letterbox_pad_value=args.letterbox_pad_value,
    )
    counts = {
        metric: {class_id: [0, 0, 0] for class_id in (0, 1)}
        for metric in ("bbox", "mask")
    }
    timings = {name: [] for name in ("preprocess", "inference", "postprocess", "total")}
    records = []
    started = time.perf_counter_ns()
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as image:
            width, height = image.size
        truth = read_yolo_polygons(label_dir / f"{image_path.stem}.txt", width=width, height=height)
        detections, timing = backend.predict(image_path)
        predictions = [
            {
                "class_id": item.class_id,
                "class_name": item.class_name,
                "score": float(item.score),
                "bbox": tuple(float(value) for value in item.bbox_xyxy_px),
                "polygon": tuple(tuple(float(value) for value in point) for point in item.polygon_xy_px),
            }
            for item in detections if len(item.polygon_xy_px) >= 3
        ]
        for metric in counts:
            for class_id in (0, 1):
                result = match_instances(
                    truth, predictions, class_id=class_id,
                    score_threshold=thresholds[class_id], iou_threshold=0.5,
                    width=width, height=height, metric=metric,
                )
                for position, value in enumerate(result):
                    counts[metric][class_id][position] += value
        for stage in timings:
            timings[stage].append(float(timing[stage]))
        records.append({
            "schema": PREDICTION_SCHEMA,
            "image_id": image_path.name,
            "image_sha256": sha256_file(image_path),
            "width": width,
            "height": height,
            "ground_truth_count_by_class": {
                CLASSES[class_id]: sum(row["class_id"] == class_id for row in truth)
                for class_id in (0, 1)
            },
            "predictions": [
                {
                    "class_id": row["class_id"], "class_name": row["class_name"],
                    "score": row["score"], "bbox_xyxy": list(row["bbox"]),
                    "polygon_xy": [list(point) for point in row["polygon"]],
                }
                for row in predictions
            ],
        })
        if args.progress_every > 0 and (index % args.progress_every == 0 or index == len(images)):
            print(f"Obstacle HBM evaluation {index}/{len(images)}: {image_path.name}", flush=True)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_predictions = predictions_output.with_suffix(predictions_output.suffix + ".tmp")
    with temporary_predictions.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    temporary_predictions.replace(predictions_output)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": "Public ROADWork validation only; auxiliary occupancy evidence, not collision safety or motion qualification",
        "dataset": {"root": str(root), "split": args.split, "images": image_manifest, "labels": label_manifest},
        "model": {"name": backend.model_info.name, "sha256": backend.model_info.sha256, "runtime_contract": backend._detector.runtime_contract()},
        "thresholds_frozen_from_float_validation": {CLASSES[key]: value for key, value in thresholds.items()},
        "fixed_iou50": {
            metric: {CLASSES[class_id]: _prf(*counts[metric][class_id]) for class_id in (0, 1)}
            for metric in counts
        },
        "timing_ms": {stage: _timing_summary(values) for stage, values in timings.items()},
        "elapsed_ms": elapsed_ms,
        "effective_fps": len(images) * 1000 / elapsed_ms,
        "predictions": {"path": str(predictions_output), "sha256": sha256_file(predictions_output), "bytes": predictions_output.stat().st_size},
        "minimum_temporal_confirmations": 2,
        "independent_collision_sensor_required": True,
        "target_camera_qualified": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": "completed", "fixed_iou50": report["fixed_iou50"], "effective_fps": report["effective_fps"], "motion_authorized": False}, sort_keys=True))


if __name__ == "__main__":
    main()
