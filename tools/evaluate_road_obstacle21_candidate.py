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
from PIL import Image, ImageDraw


EXPECTED_NAMES = {0: "static_obstacle", 1: "dynamic_obstacle"}
SINGLE_HAZARD_NAMES = {0: "road_hazard"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_thresholds(
    values: list[str], expected_names: dict[int, str] = EXPECTED_NAMES
) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"class threshold must use NAME=VALUE: {value}")
        name, raw = value.split("=", 1)
        name = name.strip()
        threshold = float(raw)
        if name not in expected_names.values():
            raise ValueError(f"unknown obstacle class threshold {name!r}")
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold for {name} must be finite in [0,1]")
        if name in parsed:
            raise ValueError(f"duplicate threshold for {name}")
        parsed[name] = threshold
    missing = set(expected_names.values()) - set(parsed)
    if missing:
        raise ValueError(f"missing class thresholds: {sorted(missing)}")
    return parsed


def parse_image_size(raw: str) -> int | tuple[int, int]:
    text = str(raw).strip().lower()
    if "x" not in text:
        value = int(text)
        if value <= 0:
            raise ValueError("image size must be positive")
        return value
    parts = text.split("x")
    if len(parts) != 2:
        raise ValueError("rectangular image size must use HEIGHTxWIDTH")
    height, width = map(int, parts)
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    return height, width


def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
    }


def component_match_counts(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    true_count, true_labels = cv2.connectedComponents(truth.astype(np.uint8), 8)
    pred_count, pred_labels = cv2.connectedComponents(prediction.astype(np.uint8), 8)
    true_count -= 1
    pred_count -= 1
    best_true_ious: list[float] = []
    for true_id in range(1, true_count + 1):
        true_component = true_labels == true_id
        candidate_ids = np.unique(pred_labels[true_component])
        best = 0.0
        for pred_id in candidate_ids:
            if pred_id == 0:
                continue
            pred_component = pred_labels == pred_id
            intersection = int(np.count_nonzero(true_component & pred_component))
            union = int(np.count_nonzero(true_component | pred_component))
            best = max(best, intersection / union if union else 0.0)
        best_true_ious.append(best)
    matched_pred_ids: set[int] = set()
    for pred_id in range(1, pred_count + 1):
        pred_component = pred_labels == pred_id
        candidate_ids = np.unique(true_labels[pred_component])
        if any(true_id != 0 for true_id in candidate_ids):
            matched_pred_ids.add(pred_id)
    return {
        "truth_components": true_count,
        "predicted_components": pred_count,
        "truth_recalled_iou_0_25": sum(value >= 0.25 for value in best_true_ious),
        "truth_recalled_iou_0_50": sum(value >= 0.50 for value in best_true_ious),
        "truth_touched": sum(value > 0.0 for value in best_true_ious),
        "predicted_components_touching_truth": len(matched_pred_ids),
        "predicted_components_without_truth_overlap": pred_count - len(matched_pred_ids),
        "best_truth_ious": best_true_ious,
    }


def _result_to_mask(
    result: Any,
    width: int,
    height: int,
    thresholds: dict[str, float],
    expected_names: dict[int, str] = EXPECTED_NAMES,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    prediction = np.zeros((height, width), dtype=bool)
    detections: list[dict[str, Any]] = []
    if result.boxes is None or result.masks is None:
        return prediction, detections
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    confidences = result.boxes.conf.detach().cpu().numpy().astype(float)
    masks = result.masks.data.detach().cpu().numpy()
    if len(classes) != len(masks):
        raise ValueError("model boxes and masks have different instance counts")
    for class_id, confidence, mask in zip(classes, confidences, masks):
        if class_id not in expected_names:
            raise ValueError(f"model emitted unexpected class id {class_id}")
        name = expected_names[class_id]
        accepted = confidence >= thresholds[name]
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        binary = mask > 0.5
        detections.append(
            {
                "class_id": int(class_id),
                "class_name": name,
                "confidence": float(confidence),
                "pixels": int(np.count_nonzero(binary)),
                "accepted": bool(accepted),
            }
        )
        if accepted:
            prediction |= binary
    return prediction, detections


def _render_overlay(
    image_path: Path,
    truth: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    caption: str,
) -> Image.Image:
    with Image.open(image_path) as handle:
        image = np.asarray(handle.convert("RGB"))
    rendered = image.copy()
    tp = truth & prediction & valid
    fp = ~truth & prediction & valid
    fn = truth & ~prediction & valid
    rendered[tp] = np.rint(0.3 * rendered[tp] + 0.7 * np.asarray([30, 220, 70])).astype(np.uint8)
    rendered[fp] = np.rint(0.3 * rendered[fp] + 0.7 * np.asarray([45, 110, 255])).astype(np.uint8)
    rendered[fn] = np.rint(0.3 * rendered[fn] + 0.7 * np.asarray([245, 45, 45])).astype(np.uint8)
    picture = Image.fromarray(rendered)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, min(picture.width, 1000), 34), fill="white")
    draw.text((6, 8), f"green=TP blue=FP red=FN | {caption}"[:150], fill="black")
    return picture


def _render_sheet(overlays: list[tuple[str, Image.Image]], output: Path) -> None:
    tile_size = (480, 294)
    columns = 2
    rows = math.ceil(len(overlays) / columns)
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "white")
    for index, (sample_id, overlay) in enumerate(overlays):
        overlay.thumbnail((tile_size[0], tile_size[1]), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", tile_size, "white")
        tile.paste(overlay, ((tile_size[0] - overlay.width) // 2, (tile_size[1] - overlay.height) // 2))
        sheet.paste(tile, ((index % columns) * tile_size[0], (index // columns) * tile_size[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def evaluate(
    model_path: Path,
    audit_report_path: Path,
    output: Path,
    *,
    thresholds: dict[str, float],
    image_size: int | tuple[int, int] = 640,
    nms_iou: float = 0.6,
    max_det: int = 1000,
    device: str = "0",
    batch: int = 8,
    expected_names: dict[int, str] = EXPECTED_NAMES,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    model_path = model_path.resolve()
    audit_report_path = audit_report_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output}")
    audit = json.loads(audit_report_path.read_text(encoding="utf-8"))
    if audit.get("schema") != "road-obstacle21-audit/1":
        raise ValueError("input is not a RoadObstacle21 audit report")
    usage = audit.get("usage", {})
    if usage.get("candidate_cross_domain_evaluation_eligible") is not True:
        raise ValueError("RoadObstacle21 audit does not authorize candidate evaluation")
    if usage.get("candidate_training_eligible") is not False:
        raise ValueError("RoadObstacle21 public validation must remain ineligible for training")
    if usage.get("motion_authorized") is not False:
        raise ValueError("public diagnostic must not authorize motion")
    records = audit.get("records", [])
    if len(records) != audit.get("validation", {}).get("images") or not records:
        raise ValueError("audit report has inconsistent validation records")
    for record in records:
        if sha256_file(Path(record["image_path"])) != record["image_sha256"]:
            raise ValueError(f"image changed after audit: {record['id']}")
        if sha256_file(Path(record["label_path"])) != record["label_sha256"]:
            raise ValueError(f"label changed after audit: {record['id']}")

    model = YOLO(str(model_path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != expected_names:
        raise ValueError(f"model class contract must be {expected_names}, got {names}")
    record_by_path = {str(Path(record["image_path"]).resolve()): record for record in records}
    sources = [record["image_path"] for record in records]
    decoder_floor = min(thresholds.values())
    started = time.perf_counter()
    predictions = model.predict(
        sources,
        imgsz=image_size,
        conf=decoder_floor,
        iou=nms_iou,
        max_det=max_det,
        device=device,
        batch=batch,
        retina_masks=True,
        verbose=False,
        stream=True,
    )
    totals = np.zeros(4, dtype=np.int64)
    component_totals = Counter()
    per_image: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    overlays: list[tuple[str, Image.Image]] = []
    for result in predictions:
        path = str(Path(result.path).resolve())
        if path not in record_by_path:
            raise ValueError(f"prediction path not in audit records: {path}")
        record = record_by_path[path]
        label = np.asarray(Image.open(record["label_path"]))
        height, width = label.shape
        truth = label == 1
        valid = label != 255
        prediction, detections = _result_to_mask(
            result, width, height, thresholds, expected_names
        )
        prediction &= valid
        tp = int(np.count_nonzero(truth & prediction))
        fp = int(np.count_nonzero(~truth & prediction & valid))
        fn = int(np.count_nonzero(truth & ~prediction))
        tn = int(np.count_nonzero(~truth & ~prediction & valid))
        totals += (tp, fp, fn, tn)
        components = component_match_counts(truth, prediction)
        for key in (
            "truth_components",
            "predicted_components",
            "truth_recalled_iou_0_25",
            "truth_recalled_iou_0_50",
            "truth_touched",
            "predicted_components_touching_truth",
            "predicted_components_without_truth_overlap",
        ):
            component_totals[key] += components[key]
        image_metrics = binary_metrics(tp, fp, fn, tn)
        latency = float(result.speed.get("inference", 0.0))
        latencies_ms.append(latency)
        row = {
            "id": record["id"],
            "image_path": path,
            "truth_obstacle_pixels": int(np.count_nonzero(truth)),
            "predicted_obstacle_pixels_in_roi": int(np.count_nonzero(prediction)),
            "accepted_detections": sum(item["accepted"] for item in detections),
            "detections": detections,
            "pixel": image_metrics,
            "components": components,
            "model_inference_ms": latency,
        }
        per_image.append(row)
        overlay = _render_overlay(
            Path(path), truth, prediction, valid,
            f"{record['id']} P={image_metrics['precision']:.2f} R={image_metrics['recall']:.2f}",
        )
        overlays.append((record["id"], overlay))
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - started) * 1000.0
    if len(per_image) != len(records):
        raise ValueError(f"model returned {len(per_image)} results for {len(records)} images")
    tp, fp, fn, tn = (int(value) for value in totals)
    report = {
        "schema": "road-obstacle21-candidate-evaluation/1",
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "model_names": names,
        "audit_report": str(audit_report_path),
        "audit_report_sha256": sha256_file(audit_report_path),
        "dataset_manifest_sha256": audit["integrity"]["manifest_sha256"],
        "parameters": {
            "image_size": image_size,
            "batch": batch,
            "device": device,
            "nms_iou": nms_iou,
            "max_detections": max_det,
            "decoder_confidence_floor": decoder_floor,
            "class_thresholds": thresholds,
            "retina_masks": True,
        },
        "images": len(per_image),
        "pixel_micro": binary_metrics(tp, fp, fn, tn),
        "component_totals": dict(component_totals),
        "component_recall": {
            "touch": component_totals["truth_touched"] / max(1, component_totals["truth_components"]),
            "iou_0_25": component_totals["truth_recalled_iou_0_25"] / max(1, component_totals["truth_components"]),
            "iou_0_50": component_totals["truth_recalled_iou_0_50"] / max(1, component_totals["truth_components"]),
        },
        "latency_ms": {
            "model_mean": statistics.fmean(latencies_ms),
            "model_median": statistics.median(latencies_ms),
            "model_p95": sorted(latencies_ms)[round(0.95 * (len(latencies_ms) - 1))],
            "wall_total": wall_ms,
        },
        "per_image": per_image,
        "scope": (
            "One-way cross-domain diagnostic on the opened public RoadObstacle21 validation set. "
            "Thresholds were supplied from prior source-domain work, not selected here. The labels contain "
            "no velocity, the benchmark test truth is private, and this report cannot establish target-vehicle safety."
        ),
        "threshold_selection_eligible": False,
        "candidate_training_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
        "artifacts": {"overlay_sheet": "review/overlay_sheet.jpg"},
    }
    output.mkdir(parents=True)
    _render_sheet(overlays, output / "review" / "overlay_sheet.jpg")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a two-role YOLO segmenter on RoadObstacle21 validation.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-threshold", action="append", required=True)
    parser.add_argument("--image-size", default="640", help="square SIZE or rectangular HEIGHTxWIDTH")
    parser.add_argument("--nms-iou", type=float, default=0.6)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--single-road-hazard-class",
        action="store_true",
        help="Require the exact LostAndFound-style {0: road_hazard} class contract",
    )
    args = parser.parse_args()
    expected_names = SINGLE_HAZARD_NAMES if args.single_road_hazard_class else EXPECTED_NAMES
    report = evaluate(
        args.model,
        args.audit_report,
        args.output,
        thresholds=parse_thresholds(args.class_threshold, expected_names),
        image_size=parse_image_size(args.image_size),
        nms_iou=args.nms_iou,
        max_det=args.max_det,
        device=args.device,
        batch=args.batch,
        expected_names=expected_names,
    )
    print(json.dumps({key: value for key, value in report.items() if key not in {"per_image"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
