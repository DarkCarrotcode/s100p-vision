from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import cv2
import numpy as np

from tools.audit_lost_and_found import sha256_file
from tools.evaluate_road_obstacle21_candidate import binary_metrics


EXPECTED_NAMES = {0: "road_hazard"}


def require_complete_nms_batch(batch: int) -> int:
    """Use one image per predict batch so Ultralytics' NMS timer cannot skip peers.

    Ultralytics checks its batch-wide NMS time limit only after finishing an
    image.  With batch > 1 an overrun can return empty Results for remaining
    images; merely counting Results therefore cannot detect the omission.
    """
    if batch != 1:
        raise ValueError(
            "component evaluation requires batch=1 so the Ultralytics NMS time limit "
            "cannot skip later images in a batch"
        )
    return batch


def parse_threshold_grid(raw: str) -> list[float]:
    parts = raw.split(":")
    if len(parts) != 3:
        raise ValueError("threshold grid must use START:STOP:STEP")
    start, stop, step = map(float, parts)
    if not all(map(math.isfinite, (start, stop, step))):
        raise ValueError("threshold grid values must be finite")
    if not (0.0 < start <= stop <= 1.0) or step <= 0.0:
        raise ValueError("threshold grid requires 0 < start <= stop <= 1 and step > 0")
    values: list[float] = []
    current = start
    while current <= stop + step * 1e-6:
        values.append(round(current, 8))
        current += step
    if len(values) > 100:
        raise ValueError("threshold grid is limited to 100 values")
    return values


def component_detection_counts(
    truth: np.ndarray, prediction: np.ndarray, iou_threshold: float
) -> dict[str, int]:
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("truth and prediction must be same-shaped two-dimensional masks")
    if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("component IoU threshold must be finite in (0,1]")
    true_count, true_labels, true_stats, _ = cv2.connectedComponentsWithStats(
        truth.astype(np.uint8), connectivity=8
    )
    pred_count, pred_labels, pred_stats, _ = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8), connectivity=8
    )
    true_components = true_count - 1
    pred_components = pred_count - 1
    overlap = (true_labels > 0) & (pred_labels > 0)
    pairs: Counter[tuple[int, int]] = Counter(
        zip(map(int, true_labels[overlap]), map(int, pred_labels[overlap]))
    )
    candidates: list[tuple[float, int, int]] = []
    for (true_id, pred_id), intersection in pairs.items():
        union = (
            int(true_stats[true_id, cv2.CC_STAT_AREA])
            + int(pred_stats[pred_id, cv2.CC_STAT_AREA])
            - intersection
        )
        iou = intersection / union if union else 0.0
        if iou >= iou_threshold:
            candidates.append((iou, true_id, pred_id))
    matched_true: set[int] = set()
    matched_pred: set[int] = set()
    for _, true_id, pred_id in sorted(candidates, reverse=True):
        if true_id not in matched_true and pred_id not in matched_pred:
            matched_true.add(true_id)
            matched_pred.add(pred_id)
    tp = len(matched_true)
    return {
        "tp": tp,
        "fp": pred_components - tp,
        "fn": true_components - tp,
        "truth_components": true_components,
        "predicted_components": pred_components,
    }


def metrics_from_counts(counts: dict[str, int]) -> dict[str, Any]:
    tp = int(counts["tp"])
    fp = int(counts["fp"])
    fn = int(counts["fn"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"counts": counts, "precision": precision, "recall": recall, "f1": f1}


def choose_threshold(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("threshold curve is empty")
    return max(
        rows,
        key=lambda row: (
            float(row["components_iou_0_25"]["f1"]),
            float(row["components_iou_0_25"]["recall"]),
            float(row["pixel"]["iou"]),
            float(row["pixel"]["precision"]),
            float(row["threshold"]),
        ),
    )


def _prediction_masks(result: Any, height: int, width: int) -> list[tuple[float, np.ndarray]]:
    if result.boxes is None or result.masks is None:
        return []
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    confidences = result.boxes.conf.detach().cpu().numpy().astype(float)
    masks = result.masks.data.detach().cpu().numpy()
    if len(classes) != len(masks):
        raise ValueError("prediction boxes and masks have inconsistent instance counts")
    output: list[tuple[float, np.ndarray]] = []
    for class_id, confidence, mask in zip(classes, confidences, masks):
        if class_id != 0:
            raise ValueError(f"model emitted unexpected class id {class_id}")
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.float32), (width, height), cv2.INTER_LINEAR)
        output.append((float(confidence), mask > 0.5))
    return output


def _truth_mask(record: dict[str, Any], report: dict[str, Any]) -> np.ndarray:
    source = Path(record["source_mask"])
    mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"cannot decode source mask: {source}")
    x0, y0, x1, y1 = map(int, report["crop_xyxy"])
    width, height = map(int, report["output_size_wh"])
    cropped = (mask[y0:y1, x0:x1] == 2).astype(np.uint8)
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def validate_conversion_report(path: Path, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != "lost-and-found-yolo-conversion/1":
        raise ValueError("conversion report is not LostAndFound YOLO data")
    for key in (
        "commercial_training_or_deployment_eligible",
        "target_vehicle_deployment_eligible",
        "motion_authorized",
    ):
        if report.get(key) is not False:
            raise ValueError(f"conversion safety flag must remain false: {key}")
    if split not in {"val", "test"}:
        raise ValueError("evaluation split must be val or test")
    records = report.get("splits", {}).get(split, {}).get("records", [])
    if not records:
        raise ValueError(f"conversion report has no records for {split}")
    if split == "test" and report.get("official_test_complete") is not True:
        raise ValueError("official test conversion is incomplete")
    for record in records:
        for path_key, hash_key in (
            ("source_mask", "source_mask_sha256"),
            ("image", "image_sha256"),
            ("label", "label_sha256"),
        ):
            artifact = Path(record[path_key])
            if sha256_file(artifact) != record[hash_key]:
                raise ValueError(f"converted dataset artifact changed: {artifact}")
    return report, records


def evaluate(
    model_path: Path,
    conversion_report_path: Path,
    output: Path,
    *,
    split: str,
    thresholds: list[float],
    image_size: int = 1024,
    batch: int = 8,
    device: str = "0",
    workers: int = 4,
    frozen_validation_report: Path | None = None,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    require_complete_nms_batch(batch)
    conversion_report_path = conversion_report_path.resolve()
    conversion, records = validate_conversion_report(conversion_report_path, split)
    if split == "test":
        if frozen_validation_report is None:
            raise ValueError("test evaluation requires --frozen-validation-report")
        frozen = json.loads(frozen_validation_report.read_text(encoding="utf-8"))
        if frozen.get("schema") != "lost-and-found-candidate-evaluation/1":
            raise ValueError("frozen validation report has the wrong schema")
        if frozen.get("split") != "val" or frozen.get("threshold_selected_on_this_split") is not True:
            raise ValueError("frozen report is not a validation threshold-selection report")
        if frozen.get("model_sha256") != sha256_file(model_path):
            raise ValueError("test model differs from frozen validation model")
        if frozen.get("conversion_report_sha256") != sha256_file(conversion_report_path):
            raise ValueError("test conversion report differs from frozen validation report")
        frozen_threshold = float(frozen["selected"]["threshold"])
        if thresholds != [frozen_threshold]:
            raise ValueError("test threshold must exactly match frozen validation selection")
    elif frozen_validation_report is not None:
        raise ValueError("validation evaluation must not use a frozen test threshold report")

    model = YOLO(str(model_path.resolve()))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != EXPECTED_NAMES:
        raise ValueError(f"model classes must be exactly {EXPECTED_NAMES}, got {names}")
    record_by_image = {str(Path(record["image"]).resolve()): record for record in records}
    sources = list(record_by_image)
    floor = min(thresholds)
    started = time.perf_counter()
    results = model.predict(
        sources,
        imgsz=image_size,
        conf=floor,
        iou=0.6,
        max_det=1000,
        device=device,
        batch=batch,
        workers=workers,
        retina_masks=True,
        stream=True,
        verbose=False,
    )
    aggregates = {
        threshold: {
            "pixel": np.zeros(4, dtype=np.int64),
            "component_025": Counter(),
            "component_050": Counter(),
        }
        for threshold in thresholds
    }
    latencies: list[float] = []
    seen: set[str] = set()
    for result in results:
        image_path = str(Path(result.path).resolve())
        if image_path not in record_by_image or image_path in seen:
            raise ValueError(f"unexpected or duplicate prediction result: {image_path}")
        seen.add(image_path)
        record = record_by_image[image_path]
        truth = _truth_mask(record, conversion)
        height, width = truth.shape
        instances = _prediction_masks(result, height, width)
        latencies.append(float(result.speed.get("inference", 0.0)))
        for threshold, aggregate in aggregates.items():
            prediction = np.zeros_like(truth)
            for confidence, mask in instances:
                if confidence >= threshold:
                    prediction |= mask
            tp = int(np.count_nonzero(truth & prediction))
            fp = int(np.count_nonzero(~truth & prediction))
            fn = int(np.count_nonzero(truth & ~prediction))
            tn = int(np.count_nonzero(~truth & ~prediction))
            aggregate["pixel"] += (tp, fp, fn, tn)
            for destination, cutoff in (("component_025", 0.25), ("component_050", 0.50)):
                counts = component_detection_counts(truth, prediction, cutoff)
                aggregate[destination].update(counts)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()
    if len(seen) != len(records):
        raise ValueError(f"model returned {len(seen)} results for {len(records)} records")

    curve = []
    for threshold in thresholds:
        aggregate = aggregates[threshold]
        tp, fp, fn, tn = map(int, aggregate["pixel"])
        curve.append(
            {
                "threshold": threshold,
                "pixel": binary_metrics(tp, fp, fn, tn),
                "components_iou_0_25": metrics_from_counts(dict(aggregate["component_025"])),
                "components_iou_0_50": metrics_from_counts(dict(aggregate["component_050"])),
            }
        )
    selected = choose_threshold(curve) if split == "val" else curve[0]
    wall_ms = (time.perf_counter() - started) * 1000.0
    report = {
        "schema": "lost-and-found-candidate-evaluation/1",
        "model": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "conversion_report": str(conversion_report_path),
        "conversion_report_sha256": sha256_file(conversion_report_path),
        "split": split,
        "images": len(records),
        "sequences": len({record["sequence"] for record in records}),
        "image_size": image_size,
        "decoder_confidence_floor": floor,
        "threshold_curve": curve,
        "selected": selected,
        "selection_rule": (
            "validation only: maximize one-to-one component F1 at IoU>=0.25, then component "
            "recall, pixel IoU, pixel precision and finally the higher threshold"
        ),
        "threshold_selected_on_this_split": split == "val",
        "latency_ms": {
            "model_mean": statistics.fmean(latencies),
            "model_median": statistics.median(latencies),
            "wall_total": wall_ms,
            "scope": "workstation timing only, not S100P or Qwen-concurrent evidence",
        },
        "scope": "LostAndFound non-commercial research-only road-hazard model",
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    if frozen_validation_report is not None:
        report["frozen_validation_report"] = str(frozen_validation_report.resolve())
        report["frozen_validation_report_sha256"] = sha256_file(frozen_validation_report)
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a LostAndFound road-hazard segmenter with pixel and component metrics."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--conversion-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--threshold-grid", default="0.05:0.90:0.05")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--frozen-validation-report", type=Path)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument(
        "--batch", type=int, default=1,
        help="Must be 1: prevents Ultralytics' batch-wide NMS timer from skipping images",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.threshold is not None:
        if not math.isfinite(args.threshold) or not 0.0 < args.threshold <= 1.0:
            raise SystemExit("--threshold must be finite in (0,1]")
        thresholds = [args.threshold]
    else:
        if args.split == "test":
            raise SystemExit("test requires an explicit frozen --threshold")
        thresholds = parse_threshold_grid(args.threshold_grid)
    report = evaluate(
        args.model,
        args.conversion_report,
        args.output,
        split=args.split,
        thresholds=thresholds,
        image_size=args.image_size,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        frozen_validation_report=args.frozen_validation_report,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "threshold_curve"}, indent=2))


if __name__ == "__main__":
    main()
