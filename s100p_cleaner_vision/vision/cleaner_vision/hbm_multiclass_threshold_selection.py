from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

from PIL import Image

from .backends.s100p_hbm_backend import S100PHbmBackend
from .hbm_dataset_evaluation import (
    IMAGE_SUFFIXES,
    bbox_iou,
    directory_manifest,
    sha256_file,
    _timing_summary,
)


REPORT_SCHEMA = "cleaner.vision-s100p-hbm-multiclass-validation-thresholds/1.0"
PREDICTION_SCHEMA = "cleaner.vision-s100p-hbm-multiclass-predictions/1.0"
DEFAULT_CLASSES = (
    "candidate_plastic",
    "candidate_pile",
    "candidate_face_mask",
    "bin",
)


def read_yolo_truth(
    label_path: Path,
    *,
    image_width: int,
    image_height: int,
    class_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
        if not 0 <= class_id < len(class_names) or any(
            not math.isfinite(value) for value in values
        ):
            raise ValueError(f"{label_path}:{line_number}: invalid class or coordinate")
        x_center, y_center, width, height = values
        if not (
            0.0 <= x_center <= 1.0
            and 0.0 <= y_center <= 1.0
            and 0.0 < width <= 1.0
            and 0.0 < height <= 1.0
        ):
            raise ValueError(f"{label_path}:{line_number}: normalized box is out of range")
        rows.append({
            "label": class_names[class_id],
            "bbox_xyxy": [
                (x_center - width / 2.0) * image_width,
                (y_center - height / 2.0) * image_height,
                (x_center + width / 2.0) * image_width,
                (y_center + height / 2.0) * image_height,
            ],
        })
    return rows


def match_counts(
    truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    label: str,
    score_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, float | int]:
    truth_by_image: dict[str, list[list[float]]] = {}
    for row in truth:
        if row["label"] == label:
            truth_by_image.setdefault(str(row["image_id"]), []).append(row["bbox_xyxy"])
    predictions_by_image: dict[str, list[dict[str, Any]]] = {}
    for row in predictions:
        if row["label"] == label and float(row["score"]) >= score_threshold:
            predictions_by_image.setdefault(str(row["image_id"]), []).append(row)

    tp = fp = 0
    for image_id in sorted(set(truth_by_image) | set(predictions_by_image)):
        boxes = truth_by_image.get(image_id, [])
        matched: set[int] = set()
        for prediction in sorted(
            predictions_by_image.get(image_id, []),
            key=lambda row: float(row["score"]),
            reverse=True,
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
    ground_truth_count = sum(len(value) for value in truth_by_image.values())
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


def select_threshold(
    curve: list[dict[str, Any]], *, minimum_recall: float
) -> tuple[dict[str, Any], bool, str]:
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


def threshold_values(floor: float, maximum: float, step: float) -> list[float]:
    if not 0.0 < floor <= maximum < 1.0 or not 0.0 < step < 1.0:
        raise ValueError("require 0 < inference floor <= maximum threshold < 1 and 0 < step < 1")
    count = int(math.floor((maximum - floor) / step + 1e-9))
    values = [round(floor + index * step, 10) for index in range(count + 1)]
    if values[-1] < maximum - 1e-9:
        values.append(maximum)
    return values


def micro_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    materialized = list(rows)
    tp = sum(int(row["tp"]) for row in materialized)
    fp = sum(int(row["fp"]) for row in materialized)
    fn = sum(int(row["fn"]) for row in materialized)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate_validation(
    backend: Any,
    dataset_root: Path,
    *,
    class_names: tuple[str, ...],
    inference_floor: float,
    maximum_threshold: float,
    threshold_step: float,
    minimum_recall: float,
    dataset_yaml: Path,
    dataset_report: Path,
    progress_every: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image_dir = dataset_root / "images" / "val"
    label_dir = dataset_root / "labels" / "val"
    images = sorted(
        (path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda value: value.name,
    )
    labels = sorted(label_dir.glob("*.txt"), key=lambda value: value.name)
    if not images or {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError("validation image and label stems must match exactly and be non-empty")
    if tuple(backend.class_names) != class_names:
        raise ValueError("backend class order does not match the frozen class order")

    truth: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    timings = {name: [] for name in ("preprocess", "inference", "postprocess", "total")}
    started_ns = time.perf_counter_ns()
    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        image_truth = read_yolo_truth(
            label_dir / f"{image_path.stem}.txt",
            image_width=width,
            image_height=height,
            class_names=class_names,
        )
        for row in image_truth:
            truth.append({"image_id": image_path.name, **row})
        detections, timing = backend.predict(image_path)
        prediction_rows = []
        for detection in detections:
            if detection.class_name not in class_names:
                raise ValueError("multiclass evaluator received an unexpected class")
            row = {
                "image_id": image_path.name,
                "label": detection.class_name,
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
            "ground_truth_count": len(image_truth),
            "predictions": prediction_rows,
        })
        if progress_every > 0 and (index % progress_every == 0 or index == len(images)):
            print(f"HBM validation {index}/{len(images)}: {image_path.name}", flush=True)
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0

    classes: dict[str, Any] = {}
    thresholds = threshold_values(inference_floor, maximum_threshold, threshold_step)
    for label in class_names:
        curve = [
            {"threshold": threshold, **match_counts(
                truth, predictions, label=label, score_threshold=threshold
            )}
            for threshold in thresholds
        ]
        selected, constraint_met, reason = select_threshold(
            curve, minimum_recall=minimum_recall
        )
        classes[label] = {
            "threshold": selected["threshold"],
            "minimum_recall": minimum_recall,
            "recall_constraint_met": constraint_met,
            "selection_reason": reason,
            "validation": {key: value for key, value in selected.items() if key != "threshold"},
            "curve": curve,
        }
    elapsed_total_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": (
            "Validation-only S100P HBM threshold selection on a public dataset; not target-camera, "
            "map, power, obstacle-safety, cleaning-target, or motion qualification"
        ),
        "selection_split": "val",
        "classes_order": list(class_names),
        "dataset": {
            "root": str(dataset_root),
            "yaml": {"path": str(dataset_yaml), "sha256": sha256_file(dataset_yaml)},
            "report": {"path": str(dataset_report), "sha256": sha256_file(dataset_report)},
            "images": directory_manifest(image_dir, images),
            "labels": directory_manifest(label_dir, labels),
            "ground_truth_count": len(truth),
        },
        "model": {
            "name": backend.model_info.name,
            "sha256": backend.model_info.sha256,
            "runtime": backend.model_info.runtime,
            "runtime_contract": backend._detector.runtime_contract(),
        },
        "inference_floor": inference_floor,
        "maximum_threshold": maximum_threshold,
        "threshold_step": threshold_step,
        "nms_iou": float(backend._detector.iou),
        "matching": "greedy score-ordered same-class box IoU >= 0.50",
        "classes": classes,
        "micro_at_selected_class_thresholds": micro_metrics(
            row["validation"] for row in classes.values()
        ),
        "all_recall_constraints_met": all(
            bool(row["recall_constraint_met"]) for row in classes.values()
        ),
        "prediction_count_at_inference_floor": len(predictions),
        "timing_ms": {stage: _timing_summary(values) for stage, values in timings.items()},
        "inference_elapsed_ms": elapsed_ms,
        "total_elapsed_ms": elapsed_total_ms,
        "effective_inference_fps": len(images) * 1000.0 / elapsed_ms,
        "public_test_opened_by_this_run": False,
        "qualification_updated": False,
        "authorized_for_autonomous_cleaning": False,
        "motion_authorized": False,
    }
    return report, records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze class thresholds from a multiclass S100P HBM on validation only"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-yaml", required=True)
    parser.add_argument("--dataset-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--class-names", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--inference-floor", type=float, default=0.01)
    parser.add_argument("--maximum-threshold", type=float, default=0.95)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--letterbox-pad-value", type=int, default=127)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    if not 0.0 <= args.minimum_recall <= 1.0:
        raise SystemExit("minimum-recall must be between zero and one")
    class_names = tuple(value.strip() for value in args.class_names.split(","))
    if not class_names or any(not value for value in class_names) or len(set(class_names)) != len(class_names):
        raise SystemExit("class-names must be a unique non-empty comma-separated list")
    threshold_values(args.inference_floor, args.maximum_threshold, args.threshold_step)
    output = Path(args.output).resolve()
    predictions_output = Path(args.predictions_output).resolve()
    if output.exists() or predictions_output.exists():
        raise SystemExit("refusing to overwrite an existing validation artifact")
    dataset_yaml = Path(args.dataset_yaml).resolve()
    dataset_report = Path(args.dataset_report).resolve()
    if not dataset_yaml.is_file() or not dataset_report.is_file():
        raise SystemExit("dataset-yaml and dataset-report must exist")

    backend = S100PHbmBackend(
        args.model,
        class_names=class_names,
        confidence=args.inference_floor,
        nms_iou=args.nms_iou,
        segmentation=False,
        letterbox_pad_value=args.letterbox_pad_value,
        max_detections=1000,
    )
    report, records = evaluate_validation(
        backend,
        Path(args.dataset_root).resolve(),
        class_names=class_names,
        inference_floor=args.inference_floor,
        maximum_threshold=args.maximum_threshold,
        threshold_step=args.threshold_step,
        minimum_recall=args.minimum_recall,
        dataset_yaml=dataset_yaml,
        dataset_report=dataset_report,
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
        "thresholds": {name: row["threshold"] for name, row in report["classes"].items()},
        "micro": report["micro_at_selected_class_thresholds"],
        "all_recall_constraints_met": report["all_recall_constraints_met"],
        "public_test_opened_by_this_run": False,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
