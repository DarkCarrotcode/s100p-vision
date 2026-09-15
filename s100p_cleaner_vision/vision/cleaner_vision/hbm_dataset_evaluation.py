from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

from PIL import Image

from .backends.s100p_hbm_backend import S100PHbmBackend


REPORT_SCHEMA = "cleaner.vision-s100p-hbm-dataset-evaluation/1.0"
PREDICTION_SCHEMA = "cleaner.vision-s100p-hbm-predictions/1.0"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_manifest(path: Path, files: list[Path]) -> dict[str, Any]:
    digest = hashlib.sha256()
    byte_count = 0
    for item in sorted(files, key=lambda value: value.name):
        size = item.stat().st_size
        byte_count += size
        digest.update(f"{item.name}\t{sha256_file(item)}\n".encode("utf-8"))
    return {
        "path": str(path),
        "files": len(files),
        "bytes": byte_count,
        "manifest_sha256": digest.hexdigest(),
    }


def bbox_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(value) for value in a)
    bx1, by1, bx2, by2 = (float(value) for value in b)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def read_yolo_truth(
    label_path: Path, *, image_width: int, image_height: int
) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for line_number, raw in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected five YOLO fields")
        class_id = int(fields[0])
        values = [float(value) for value in fields[1:]]
        if class_id != 0 or any(not math.isfinite(value) for value in values):
            raise ValueError(f"{label_path}:{line_number}: invalid class or coordinate")
        x_center, y_center, width, height = values
        if not (
            0.0 <= x_center <= 1.0
            and 0.0 <= y_center <= 1.0
            and 0.0 < width <= 1.0
            and 0.0 < height <= 1.0
        ):
            raise ValueError(f"{label_path}:{line_number}: normalized box is out of range")
        boxes.append((
            (x_center - width / 2.0) * image_width,
            (y_center - height / 2.0) * image_height,
            (x_center + width / 2.0) * image_width,
            (y_center + height / 2.0) * image_height,
        ))
    return boxes


def _match_counts(
    truth: dict[str, list[tuple[float, float, float, float]]],
    predictions: list[dict[str, Any]],
    *,
    iou_threshold: float,
    score_threshold: float,
) -> dict[str, float | int]:
    by_image: dict[str, list[dict[str, Any]]] = {}
    for prediction in predictions:
        if float(prediction["score"]) >= score_threshold:
            by_image.setdefault(str(prediction["image_id"]), []).append(prediction)
    tp = fp = 0
    for image_id in sorted(set(truth) | set(by_image)):
        boxes = truth.get(image_id, [])
        matched: set[int] = set()
        for prediction in sorted(
            by_image.get(image_id, []), key=lambda row: float(row["score"]), reverse=True
        ):
            candidates = [
                (bbox_iou(prediction["bbox_xyxy"], box), index)
                for index, box in enumerate(boxes)
                if index not in matched
            ]
            best_iou, best_index = max(candidates, default=(0.0, -1))
            if best_iou >= iou_threshold:
                tp += 1
                matched.add(best_index)
            else:
                fp += 1
    ground_truth_count = sum(len(value) for value in truth.values())
    fn = ground_truth_count - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / ground_truth_count if ground_truth_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def average_precision(
    truth: dict[str, list[tuple[float, float, float, float]]],
    predictions: list[dict[str, Any]],
    *,
    iou_threshold: float,
) -> float:
    ground_truth_count = sum(len(value) for value in truth.values())
    if ground_truth_count == 0:
        return 0.0
    matched: dict[str, set[int]] = {}
    true_positives: list[int] = []
    false_positives: list[int] = []
    for prediction in sorted(predictions, key=lambda row: float(row["score"]), reverse=True):
        image_id = str(prediction["image_id"])
        image_truth = truth.get(image_id, [])
        used = matched.setdefault(image_id, set())
        candidates = [
            (bbox_iou(prediction["bbox_xyxy"], box), index)
            for index, box in enumerate(image_truth)
            if index not in used
        ]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        is_true = best_iou >= iou_threshold
        true_positives.append(1 if is_true else 0)
        false_positives.append(0 if is_true else 1)
        if is_true:
            used.add(best_index)

    cumulative_tp = cumulative_fp = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for true_positive, false_positive in zip(true_positives, false_positives):
        cumulative_tp += true_positive
        cumulative_fp += false_positive
        recalls.append(cumulative_tp / ground_truth_count)
        precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
    # COCO-style 101-point interpolation, without area buckets. Because the
    # detector has a finite inference floor, the value is explicitly a lower
    # bound when recall below that floor is unavailable.
    samples = []
    for index in range(101):
        recall_level = index / 100.0
        samples.append(max(
            (precision for recall, precision in zip(recalls, precisions) if recall >= recall_level),
            default=0.0,
        ))
    return statistics.fmean(samples)


def _timing_summary(values: list[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    def percentile(fraction: float) -> float | None:
        if not ordered:
            return None
        return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values) if values else None,
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": max(values) if values else None,
    }


def evaluate_dataset(
    backend: Any,
    dataset_root: Path,
    *,
    split: str,
    fixed_threshold: float,
    ap_iou_thresholds: tuple[float, ...],
    expected_image_manifest: str | None = None,
    expected_label_manifest: str | None = None,
    progress_every: int = 100,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    images = sorted(
        (path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda value: value.name,
    )
    labels = sorted(label_dir.glob("*.txt"), key=lambda value: value.name)
    if not images:
        raise ValueError("dataset split contains no images")
    if {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError("image and label stems do not match exactly")
    image_manifest = directory_manifest(image_dir, images)
    label_manifest = directory_manifest(label_dir, labels)
    if expected_image_manifest and image_manifest["manifest_sha256"] != expected_image_manifest:
        raise ValueError("image directory manifest SHA-256 mismatch")
    if expected_label_manifest and label_manifest["manifest_sha256"] != expected_label_manifest:
        raise ValueError("label directory manifest SHA-256 mismatch")

    truth: dict[str, list[tuple[float, float, float, float]]] = {}
    predictions: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    timings = {name: [] for name in ("preprocess", "inference", "postprocess", "total")}
    started_ns = time.perf_counter_ns()
    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = read_yolo_truth(
            label_dir / f"{image_path.stem}.txt",
            image_width=width,
            image_height=height,
        )
        truth[image_path.name] = boxes
        detections, timing = backend.predict(image_path)
        prediction_rows = []
        for detection in detections:
            if detection.class_id != 0 or detection.class_name != "litter":
                raise ValueError("single-class evaluator received an unexpected class")
            row = {
                "image_id": image_path.name,
                "score": float(detection.score),
                "bbox_xyxy": [float(value) for value in detection.bbox_xyxy_px],
            }
            predictions.append(row)
            prediction_rows.append({key: value for key, value in row.items() if key != "image_id"})
        for stage in timings:
            value = float(timing[stage])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("backend timing must be finite and nonnegative")
            timings[stage].append(value)
        records.append({
            "schema": PREDICTION_SCHEMA,
            "image_id": image_path.name,
            "image_sha256": sha256_file(image_path),
            "width": width,
            "height": height,
            "ground_truth_count": len(boxes),
            "predictions": prediction_rows,
        })
        if progress_every > 0 and (index % progress_every == 0 or index == len(images)):
            print(f"HBM evaluation {index}/{len(images)}: {image_path.name}", flush=True)
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0

    fixed = _match_counts(
        truth,
        predictions,
        iou_threshold=0.50,
        score_threshold=fixed_threshold,
    )
    ap = {
        f"{threshold:.2f}": average_precision(
            truth, predictions, iou_threshold=threshold
        )
        for threshold in ap_iou_thresholds
    }
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": (
            "S100P HBM accuracy on a named public frozen split; not target-camera, "
            "map, power, obstacle-safety, or motion qualification"
        ),
        "dataset": {
            "root": str(dataset_root),
            "split": split,
            "images": image_manifest,
            "labels": label_manifest,
            "ground_truth_count": sum(len(value) for value in truth.values()),
        },
        "model": {
            "name": backend.model_info.name,
            "sha256": backend.model_info.sha256,
            "runtime": backend.model_info.runtime,
            "runtime_contract": backend._detector.runtime_contract(),
        },
        "inference_floor": float(backend._detector.confidence),
        "nms_iou": float(backend._detector.iou),
        "prediction_count_at_inference_floor": len(predictions),
        "fixed_iou50": {
            "confidence": fixed_threshold,
            **fixed,
        },
        "ap_101_point_no_area_buckets": {
            "note": (
                "Lower-bound AP because predictions below inference_floor are unavailable; "
                "not numerically interchangeable with Ultralytics/COCO mAP."
            ),
            "per_iou": ap,
            "map50": ap.get("0.50"),
            "map50_95": statistics.fmean(ap.values()) if ap else None,
        },
        "timing_ms": {stage: _timing_summary(values) for stage, values in timings.items()},
        "elapsed_ms": elapsed_ms,
        "effective_fps": len(images) * 1000.0 / elapsed_ms,
        "qualification_updated": False,
        "motion_authorized": False,
    }
    return report, records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a final S100P litter HBM on a frozen YOLO split"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--inference-floor", type=float, default=0.001)
    parser.add_argument("--fixed-threshold", type=float, default=0.11)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--letterbox-pad-value", type=int, default=127)
    parser.add_argument("--expected-image-manifest-sha256")
    parser.add_argument("--expected-label-manifest-sha256")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if not 0.0 < args.inference_floor <= args.fixed_threshold < 1.0:
        raise SystemExit("require 0 < inference-floor <= fixed-threshold < 1")
    output = Path(args.output).resolve()
    predictions_output = Path(args.predictions_output).resolve()
    if output.exists() or predictions_output.exists():
        raise SystemExit("refusing to overwrite an existing evaluation artifact")

    backend = S100PHbmBackend(
        args.model,
        class_names=("litter",),
        confidence=args.inference_floor,
        nms_iou=args.nms_iou,
        segmentation=False,
        letterbox_pad_value=args.letterbox_pad_value,
    )
    report, records = evaluate_dataset(
        backend,
        Path(args.dataset_root).resolve(),
        split=args.split,
        fixed_threshold=args.fixed_threshold,
        ap_iou_thresholds=tuple(index / 100.0 for index in range(50, 100, 5)),
        expected_image_manifest=args.expected_image_manifest_sha256,
        expected_label_manifest=args.expected_label_manifest_sha256,
        progress_every=args.progress_every,
    )
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_temporary = predictions_output.with_suffix(predictions_output.suffix + ".tmp")
    with predictions_temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    predictions_temporary.replace(predictions_output)
    report["predictions"] = {
        "path": str(predictions_output),
        "sha256": sha256_file(predictions_output),
        "bytes": predictions_output.stat().st_size,
        "records": len(records),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "output": str(output),
        "fixed_iou50": report["fixed_iou50"],
        "ap": report["ap_101_point_no_area_buckets"],
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
