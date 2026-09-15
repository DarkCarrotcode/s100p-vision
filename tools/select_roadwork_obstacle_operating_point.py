from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.analyze_roadwork_obstacle_failures import (
    _validate_evaluation,
    greedy_class_agnostic_match,
    parse_yolo_polygons,
)
from tools.evaluate_roadwork_obstacle_candidate import (
    EXPECTED_NAMES,
    sha256_file,
    validate_candidate_contract,
)


def _metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_thresholds(thresholds: list[float]) -> list[float]:
    values = [float(value) for value in thresholds]
    if not values:
        raise ValueError("at least one confidence threshold is required")
    if not all(np.isfinite(value) and 0.0 < value < 1.0 for value in values):
        raise ValueError("confidence thresholds must be finite and in (0, 1)")
    if values != sorted(set(values)):
        raise ValueError("confidence thresholds must be strictly increasing and unique")
    return values


def class_threshold_curve(
    frames: list[dict],
    class_index: int,
    thresholds: list[float],
    *,
    match_iou: float,
) -> list[dict]:
    thresholds = validate_thresholds(thresholds)
    if class_index not in EXPECTED_NAMES:
        raise ValueError(f"unexpected class index: {class_index}")
    rows = []
    for threshold in thresholds:
        tp = fp = fn = 0
        for frame in frames:
            ground_truth_mask = frame["ground_truth_classes"] == class_index
            prediction_mask = (
                (frame["predicted_classes"] == class_index)
                & (frame["predicted_confidences"] >= threshold)
            )
            ground_truth_boxes = frame["ground_truth_boxes"][ground_truth_mask]
            predicted_boxes = frame["predicted_boxes"][prediction_mask]
            matching = greedy_class_agnostic_match(
                ground_truth_boxes,
                np.full(len(ground_truth_boxes), class_index, dtype=np.int64),
                predicted_boxes,
                np.full(len(predicted_boxes), class_index, dtype=np.int64),
                frame["predicted_confidences"][prediction_mask],
                match_iou,
            )
            tp += len(matching["matches"])
            fp += len(matching["unmatched_predictions"])
            fn += len(matching["unmatched_ground_truth"])
        row = {"confidence": threshold, **_metrics(tp, fp, fn)}
        row["predictions"] = tp + fp
        row["ground_truth"] = tp + fn
        rows.append(row)
    return rows


def select_best_f1(curve: list[dict]) -> dict:
    if not curve:
        raise ValueError("threshold curve must not be empty")
    return dict(max(curve, key=lambda row: (
        row["f1"], row["recall"], row["precision"], row["confidence"]
    )))


def select_recall_constrained(curve: list[dict], minimum_recall: float) -> dict | None:
    if not np.isfinite(minimum_recall) or not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum recall must be finite and in (0, 1]")
    eligible = [row for row in curve if row["recall"] >= minimum_recall]
    if not eligible:
        return None
    return dict(max(eligible, key=lambda row: (
        row["precision"], row["f1"], row["recall"], row["confidence"]
    )))


def _micro_metrics(selected: dict[str, dict]) -> dict:
    tp = sum(int(row["true_positive"]) for row in selected.values())
    fp = sum(int(row["false_positive"]) for row in selected.values())
    fn = sum(int(row["false_negative"]) for row in selected.values())
    return _metrics(tp, fp, fn)


def select_operating_point(
    model_path: Path,
    dataset_yaml: Path,
    candidate_evaluation_path: Path,
    output: Path,
    *,
    thresholds: list[float],
    minimum_recall: float = 0.50,
    image_size: int = 640,
    nms_iou: float = 0.60,
    match_iou: float = 0.50,
    max_det: int = 3000,
    device: str = "0",
) -> dict:
    from ultralytics import YOLO

    thresholds = validate_thresholds(thresholds)
    if not np.isfinite(minimum_recall) or not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum recall must be finite and in (0, 1]")
    if image_size <= 0 or max_det <= 0:
        raise ValueError("image size and max detections must be positive")
    if not 0.0 < nms_iou <= 1.0 or not 0.0 < match_iou <= 1.0:
        raise ValueError("NMS and match IoU thresholds must be in (0, 1]")

    model_path = model_path.resolve()
    dataset_yaml = dataset_yaml.resolve()
    candidate_evaluation_path = candidate_evaluation_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite operating-point selection: {output}")
    conversion_report_path, conversion = validate_candidate_contract(dataset_yaml)
    evaluation = _validate_evaluation(
        candidate_evaluation_path, model_path, dataset_yaml, conversion_report_path
    )

    model = YOLO(str(model_path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != EXPECTED_NAMES:
        raise ValueError(f"model class contract must be {EXPECTED_NAMES}, got {names}")
    records = conversion["splits"]["val"]["records"]
    inference_floor = thresholds[0]
    results = model.predict(
        source=[record["image"] for record in records],
        imgsz=image_size,
        conf=inference_floor,
        iou=nms_iou,
        max_det=max_det,
        device=device,
        stream=False,
        verbose=False,
    )
    if len(results) != len(records):
        raise ValueError("prediction count differs from audited validation records")

    frames = []
    for record, result in zip(records, results):
        label_path = Path(record["label"])
        if sha256_file(label_path) != record["label_sha256"]:
            raise ValueError(f"validation label hash drift: {label_path}")
        ground_truth_boxes, ground_truth_classes = parse_yolo_polygons(label_path)
        if result.boxes is None:
            predicted_boxes = np.empty((0, 4), dtype=np.float64)
            predicted_classes = np.empty((0,), dtype=np.int64)
            predicted_confidences = np.empty((0,), dtype=np.float64)
        else:
            predicted_boxes = result.boxes.xyxyn.detach().cpu().numpy().astype(np.float64)
            predicted_classes = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
            predicted_confidences = result.boxes.conf.detach().cpu().numpy().astype(np.float64)
        frames.append({
            "ground_truth_boxes": ground_truth_boxes,
            "ground_truth_classes": ground_truth_classes,
            "predicted_boxes": predicted_boxes,
            "predicted_classes": predicted_classes,
            "predicted_confidences": predicted_confidences,
        })

    classes = {}
    constrained = {}
    balanced = {}
    for class_index, class_name in EXPECTED_NAMES.items():
        curve = class_threshold_curve(
            frames, class_index, thresholds, match_iou=match_iou
        )
        best_f1 = select_best_f1(curve)
        recall_constrained = select_recall_constrained(curve, minimum_recall)
        classes[class_name] = {
            "class_index": class_index,
            "curve": curve,
            "best_f1": best_f1,
            "recall_constrained": recall_constrained,
            "recall_constraint_met": recall_constrained is not None,
            "maximum_observed_recall": max(row["recall"] for row in curve),
        }
        balanced[class_name] = best_f1
        if recall_constrained is not None:
            constrained[class_name] = recall_constrained

    all_constraints_met = len(constrained) == len(EXPECTED_NAMES)
    report = {
        "schema": "roadwork-obstacle-operating-point-selection/1",
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "dataset_yaml": str(dataset_yaml),
        "dataset_yaml_sha256": sha256_file(dataset_yaml),
        "conversion_report": str(conversion_report_path),
        "conversion_report_sha256": sha256_file(conversion_report_path),
        "candidate_evaluation": str(candidate_evaluation_path),
        "candidate_evaluation_sha256": sha256_file(candidate_evaluation_path),
        "validation_images": len(records),
        "parameters": {
            "image_size": image_size,
            "inference_confidence_floor": inference_floor,
            "confidence_thresholds": thresholds,
            "nms_iou": nms_iou,
            "box_match_iou": match_iou,
            "max_detections": max_det,
            "minimum_class_recall": minimum_recall,
            "device": device,
        },
        "classes": classes,
        "balanced_f1_profile": {
            "class_thresholds": {
                name: row["confidence"] for name, row in balanced.items()
            },
            "class_metrics": balanced,
            "micro_metrics": _micro_metrics(balanced),
        },
        "recall_constrained_profile": {
            "constraint_met_for_all_classes": all_constraints_met,
            "minimum_class_recall": minimum_recall,
            "class_thresholds": (
                {name: row["confidence"] for name, row in constrained.items()}
                if all_constraints_met else None
            ),
            "class_metrics": constrained,
            "micro_metrics": _micro_metrics(constrained) if all_constraints_met else None,
        },
        "selection_scope": (
            "Class-aware greedy box-IoU operating-point selection on the frozen ROADWork source "
            "validation split. It is not mask-IoU threshold selection, target-camera validation, "
            "an independent safety channel, or permission to move the vehicle."
        ),
        "candidate_evaluation_target_vehicle_deployment_eligible": evaluation[
            "target_vehicle_deployment_eligible"
        ],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _threshold_grid(start: float, stop: float, step: float) -> list[float]:
    if not all(np.isfinite(value) for value in (start, stop, step)) or step <= 0.0:
        raise ValueError("threshold grid values must be finite and step must be positive")
    if start <= 0.0 or stop >= 1.0 or stop < start:
        raise ValueError("threshold grid must satisfy 0 < start <= stop < 1")
    count = int(np.floor((stop - start) / step + 1e-9))
    values = [round(start + index * step, 10) for index in range(count + 1)]
    if values[-1] < stop - 1e-9:
        values.append(round(stop, 10))
    return validate_thresholds(values)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select audited class-specific ROADWork obstacle confidence thresholds"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--candidate-evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold-start", type=float, default=0.01)
    parser.add_argument("--threshold-stop", type=float, default=0.90)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=3000)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    report = select_operating_point(
        args.model,
        args.dataset,
        args.candidate_evaluation,
        args.output,
        thresholds=_threshold_grid(
            args.threshold_start, args.threshold_stop, args.threshold_step
        ),
        minimum_recall=args.minimum_recall,
        image_size=args.image_size,
        nms_iou=args.nms_iou,
        match_iou=args.match_iou,
        max_det=args.max_det,
        device=args.device,
    )
    print(json.dumps({
        "balanced_f1_profile": report["balanced_f1_profile"],
        "recall_constrained_profile": report["recall_constrained_profile"],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
