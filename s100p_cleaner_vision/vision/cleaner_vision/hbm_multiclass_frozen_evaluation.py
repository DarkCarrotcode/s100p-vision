from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

from PIL import Image

from .backends.s100p_hbm_backend import S100PHbmBackend
from .hbm_dataset_evaluation import IMAGE_SUFFIXES, directory_manifest, sha256_file, _timing_summary
from .hbm_multiclass_threshold_selection import (
    DEFAULT_CLASSES,
    match_counts,
    micro_metrics,
    read_yolo_truth,
)


REPORT_SCHEMA = "cleaner.vision-s100p-hbm-multiclass-frozen-test/1.0"
PREDICTION_SCHEMA = "cleaner.vision-s100p-hbm-multiclass-test-predictions/1.0"


def load_frozen_thresholds(
    path: Path,
    *,
    expected_sha256: str,
    model_sha256: str,
    dataset_yaml: Path,
    dataset_report: Path,
    class_names: tuple[str, ...],
) -> tuple[dict[str, float], dict[str, Any]]:
    if sha256_file(path) != expected_sha256.lower():
        raise ValueError("validation threshold report SHA-256 mismatch")
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        report.get("schema")
        != "cleaner.vision-s100p-hbm-multiclass-validation-thresholds/1.0"
        or report.get("selection_split") != "val"
        or report.get("model", {}).get("sha256") != model_sha256
        or tuple(report.get("classes_order", ())) != class_names
        or report.get("all_recall_constraints_met") is not True
        or report.get("public_test_opened_by_this_run") is not False
        or report.get("dataset", {}).get("yaml", {}).get("sha256") != sha256_file(dataset_yaml)
        or report.get("dataset", {}).get("report", {}).get("sha256") != sha256_file(dataset_report)
    ):
        raise ValueError("threshold report is not an unopened validation-selected model-bound artifact")
    classes = report.get("classes", {})
    if tuple(classes) != class_names:
        raise ValueError("threshold report class table is not exact")
    thresholds: dict[str, float] = {}
    for name in class_names:
        row = classes[name]
        threshold = float(row["threshold"])
        if (
            not math.isfinite(threshold)
            or not float(report["inference_floor"]) <= threshold < 1.0
            or row.get("recall_constraint_met") is not True
        ):
            raise ValueError("threshold report contains an invalid class operating point")
        thresholds[name] = threshold
    return thresholds, report


def evaluate_frozen_test(
    backend: Any,
    dataset_root: Path,
    *,
    class_names: tuple[str, ...],
    thresholds: dict[str, float],
    threshold_report: Path,
    threshold_report_sha256: str,
    dataset_yaml: Path,
    dataset_report: Path,
    progress_every: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image_dir = dataset_root / "images" / "test"
    label_dir = dataset_root / "labels" / "test"
    images = sorted(
        (path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda value: value.name,
    )
    labels = sorted(label_dir.glob("*.txt"), key=lambda value: value.name)
    if not images or {path.stem for path in images} != {path.stem for path in labels}:
        raise ValueError("test image and label stems must match exactly and be non-empty")
    if tuple(backend.class_names) != class_names or tuple(thresholds) != class_names:
        raise ValueError("backend, threshold and frozen class orders must match")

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
        truth.extend({"image_id": image_path.name, **row} for row in image_truth)
        detections, timing = backend.predict(image_path)
        prediction_rows = []
        for detection in detections:
            if detection.class_name not in class_names:
                raise ValueError("frozen evaluator received an unexpected class")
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
            print(f"frozen HBM test {index}/{len(images)}: {image_path.name}", flush=True)
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0

    classes = {
        name: {
            "threshold": thresholds[name],
            **match_counts(truth, predictions, label=name, score_threshold=thresholds[name]),
        }
        for name in class_names
    }
    report = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": (
            "One-time public held-out test diagnosis using validation-frozen thresholds; not target-camera, "
            "map, obstacle-safety, cleaning-target, power, or motion qualification"
        ),
        "split": "test",
        "threshold_source": {
            "selection_split": "val",
            "path": str(threshold_report),
            "sha256": threshold_report_sha256,
            "post_test_tuning_prohibited": True,
        },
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
        "inference_floor": float(backend._detector.confidence),
        "nms_iou": float(backend._detector.iou),
        "matching": "greedy score-ordered same-class box IoU >= 0.50",
        "classes": classes,
        "micro": micro_metrics(classes.values()),
        "prediction_count_at_inference_floor": len(predictions),
        "timing_ms": {stage: _timing_summary(values) for stage, values in timings.items()},
        "elapsed_ms": elapsed_ms,
        "effective_fps": len(images) * 1000.0 / elapsed_ms,
        "public_test_opened": True,
        "qualification_updated": False,
        "authorized_for_autonomous_cleaning": False,
        "motion_authorized": False,
    }
    return report, records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a multiclass S100P HBM once on test using validation-frozen thresholds"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--dataset-yaml", required=True)
    parser.add_argument("--dataset-report", required=True)
    parser.add_argument("--threshold-report", required=True)
    parser.add_argument("--expected-threshold-report-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--class-names", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--letterbox-pad-value", type=int, default=127)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    class_names = tuple(value.strip() for value in args.class_names.split(","))
    if not class_names or any(not value for value in class_names) or len(set(class_names)) != len(class_names):
        raise SystemExit("class-names must be a unique non-empty comma-separated list")
    output = Path(args.output).resolve()
    predictions_output = Path(args.predictions_output).resolve()
    if output.exists() or predictions_output.exists():
        raise SystemExit("refusing to overwrite an existing held-out test artifact")
    model = Path(args.model).resolve()
    dataset_yaml = Path(args.dataset_yaml).resolve()
    dataset_report = Path(args.dataset_report).resolve()
    threshold_report = Path(args.threshold_report).resolve()
    for path in (model, dataset_yaml, dataset_report, threshold_report):
        if not path.is_file():
            raise SystemExit(f"required input does not exist: {path}")
    model_sha256 = sha256_file(model)
    thresholds, frozen = load_frozen_thresholds(
        threshold_report,
        expected_sha256=args.expected_threshold_report_sha256,
        model_sha256=model_sha256,
        dataset_yaml=dataset_yaml,
        dataset_report=dataset_report,
        class_names=class_names,
    )
    backend = S100PHbmBackend(
        model,
        class_names=class_names,
        confidence=float(frozen["inference_floor"]),
        nms_iou=args.nms_iou,
        segmentation=False,
        letterbox_pad_value=args.letterbox_pad_value,
        max_detections=1000,
    )
    report, records = evaluate_frozen_test(
        backend,
        Path(args.dataset_root).resolve(),
        class_names=class_names,
        thresholds=thresholds,
        threshold_report=threshold_report,
        threshold_report_sha256=args.expected_threshold_report_sha256.lower(),
        dataset_yaml=dataset_yaml,
        dataset_report=dataset_report,
        progress_every=args.progress_every,
    )
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_predictions = predictions_output.with_suffix(predictions_output.suffix + ".tmp")
    with temporary_predictions.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary_predictions.replace(predictions_output)
    report["predictions"] = {
        "path": str(predictions_output),
        "sha256": sha256_file(predictions_output),
        "bytes": predictions_output.stat().st_size,
        "records": len(records),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_output.replace(output)
    print(json.dumps({
        "status": report["status"],
        "micro": report["micro"],
        "classes": report["classes"],
        "post_test_tuning_prohibited": True,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
