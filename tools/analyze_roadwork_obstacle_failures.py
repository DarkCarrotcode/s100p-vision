from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.evaluate_roadwork_obstacle_candidate import (
    EXPECTED_NAMES,
    sha256_file,
    validate_candidate_contract,
)


SIZE_BINS = (
    ("tiny", 0.0, 16.0**2),
    ("small", 16.0**2, 32.0**2),
    ("medium", 32.0**2, 96.0**2),
    ("large", 96.0**2, float("inf")),
)


def _sha256_text(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def parse_yolo_polygons(path: Path) -> tuple[np.ndarray, np.ndarray]:
    boxes: list[list[float]] = []
    classes: list[int] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        values = raw.split()
        if len(values) < 7 or (len(values) - 1) % 2:
            raise ValueError(f"invalid segmentation label at {path}:{line_number}")
        class_index = int(values[0])
        if class_index not in EXPECTED_NAMES:
            raise ValueError(f"unexpected class {class_index} at {path}:{line_number}")
        coordinates = np.asarray([float(value) for value in values[1:]], dtype=np.float64)
        if not np.isfinite(coordinates).all() or np.any(coordinates < 0.0) or np.any(coordinates > 1.0):
            raise ValueError(f"invalid normalized coordinate at {path}:{line_number}")
        xs = coordinates[0::2]
        ys = coordinates[1::2]
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"degenerate polygon box at {path}:{line_number}")
        boxes.append(box)
        classes.append(class_index)
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4), np.asarray(classes, dtype=np.int64)


def box_iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64).reshape(-1, 4)
    second = np.asarray(second, dtype=np.float64).reshape(-1, 4)
    if not len(first) or not len(second):
        return np.zeros((len(first), len(second)), dtype=np.float64)
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.prod(np.maximum(bottom_right - top_left, 0.0), axis=2)
    first_area = np.prod(np.maximum(first[:, 2:] - first[:, :2], 0.0), axis=1)
    second_area = np.prod(np.maximum(second[:, 2:] - second[:, :2], 0.0), axis=1)
    union = first_area[:, None] + second_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)


def greedy_class_agnostic_match(
    ground_truth_boxes: np.ndarray,
    ground_truth_classes: np.ndarray,
    predicted_boxes: np.ndarray,
    predicted_classes: np.ndarray,
    predicted_confidences: np.ndarray,
    iou_threshold: float,
) -> dict:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be in (0, 1]")
    ious = box_iou_matrix(ground_truth_boxes, predicted_boxes)
    pairs = []
    for gt_index, pred_index in np.argwhere(ious >= iou_threshold):
        pairs.append((
            float(ious[gt_index, pred_index]),
            float(predicted_confidences[pred_index]),
            int(gt_index),
            int(pred_index),
        ))
    pairs.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches = []
    for iou, confidence, gt_index, pred_index in pairs:
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
        matches.append({
            "ground_truth_index": gt_index,
            "prediction_index": pred_index,
            "iou": iou,
            "confidence": confidence,
            "correct_class": bool(
                int(ground_truth_classes[gt_index]) == int(predicted_classes[pred_index])
            ),
        })
    return {
        "matches": matches,
        "unmatched_ground_truth": sorted(set(range(len(ground_truth_boxes))) - matched_gt),
        "unmatched_predictions": sorted(set(range(len(predicted_boxes))) - matched_pred),
    }


def model_input_box_area(
    box: np.ndarray | list[float], decoded_size: tuple[int, int] | list[int], image_size: int
) -> float:
    width, height = (int(decoded_size[0]), int(decoded_size[1]))
    if width <= 0 or height <= 0 or image_size <= 0:
        raise ValueError("decoded dimensions and image size must be positive")
    x1, y1, x2, y2 = (float(value) for value in box)
    scale = min(image_size / width, image_size / height)
    return max(0.0, x2 - x1) * width * scale * max(0.0, y2 - y1) * height * scale


def size_bin(area_at_model_input: float) -> str:
    if not np.isfinite(area_at_model_input) or area_at_model_input < 0.0:
        raise ValueError("box area must be finite and non-negative")
    for name, minimum, maximum in SIZE_BINS:
        if minimum <= area_at_model_input < maximum:
            return name
    raise AssertionError("unreachable size bin")


def _counter_payload(counter: dict[str, int]) -> dict:
    ground_truth = int(counter.get("ground_truth", 0))
    correct = int(counter.get("correct_class", 0))
    localized_wrong = int(counter.get("wrong_class", 0))
    missed = int(counter.get("missed", 0))
    return {
        "ground_truth": ground_truth,
        "correct_class": correct,
        "wrong_class": localized_wrong,
        "missed": missed,
        "correct_class_recall": correct / ground_truth if ground_truth else None,
        "class_agnostic_localization_recall": (
            (correct + localized_wrong) / ground_truth if ground_truth else None
        ),
    }


def _validate_evaluation(
    evaluation_path: Path, model_path: Path, dataset_yaml: Path, conversion_report: Path
) -> dict:
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    if evaluation.get("schema") != "roadwork-obstacle-candidate-evaluation/1":
        raise ValueError("candidate evaluation schema is not supported")
    if evaluation.get("model_sha256") != sha256_file(model_path):
        raise ValueError("candidate evaluation is not bound to this model")
    if evaluation.get("dataset_yaml_sha256") != sha256_file(dataset_yaml):
        raise ValueError("candidate evaluation is not bound to this dataset YAML")
    if evaluation.get("conversion_report_sha256") != sha256_file(conversion_report):
        raise ValueError("candidate evaluation is not bound to this conversion report")
    if evaluation.get("target_vehicle_deployment_eligible") is not False:
        raise ValueError("public candidate evaluation must not claim target deployment")
    if evaluation.get("motion_authorized") is not False:
        raise ValueError("public candidate evaluation must not authorize motion")
    return evaluation


def analyze(
    model_path: Path,
    dataset_yaml: Path,
    candidate_evaluation_path: Path,
    output: Path,
    *,
    image_size: int = 640,
    confidence: float = 0.20,
    nms_iou: float = 0.60,
    match_iou: float = 0.50,
    max_det: int = 1000,
    device: str = "0",
) -> dict:
    from ultralytics import YOLO

    model_path = model_path.resolve()
    dataset_yaml = dataset_yaml.resolve()
    candidate_evaluation_path = candidate_evaluation_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite failure diagnostic: {output}")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    conversion_report_path, conversion = validate_candidate_contract(dataset_yaml)
    evaluation = _validate_evaluation(
        candidate_evaluation_path, model_path, dataset_yaml, conversion_report_path
    )
    model = YOLO(str(model_path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != EXPECTED_NAMES:
        raise ValueError(f"model class contract must be {EXPECTED_NAMES}, got {names}")

    records = conversion["splits"]["val"]["records"]
    results = model.predict(
        source=[record["image"] for record in records],
        imgsz=image_size,
        conf=confidence,
        iou=nms_iou,
        max_det=max_det,
        device=device,
        stream=False,
        verbose=False,
    )
    if len(results) != len(records):
        raise ValueError("prediction count differs from audited validation records")

    size_counters: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    false_positive_counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    group_counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    image_rows = []
    total_predictions = 0

    for record, result in zip(records, results):
        label_path = Path(record["label"])
        if _sha256_text(label_path) != record["label_sha256"]:
            raise ValueError(f"validation label hash drift: {label_path}")
        gt_boxes, gt_classes = parse_yolo_polygons(label_path)
        if result.boxes is None:
            pred_boxes = np.empty((0, 4), dtype=np.float64)
            pred_classes = np.empty((0,), dtype=np.int64)
            pred_confidences = np.empty((0,), dtype=np.float64)
        else:
            pred_boxes = result.boxes.xyxyn.detach().cpu().numpy().astype(np.float64)
            pred_classes = result.boxes.cls.detach().cpu().numpy().astype(np.int64)
            pred_confidences = result.boxes.conf.detach().cpu().numpy().astype(np.float64)
        total_predictions += len(pred_boxes)
        matching = greedy_class_agnostic_match(
            gt_boxes, gt_classes, pred_boxes, pred_classes, pred_confidences, match_iou
        )
        gt_outcomes = {index: "missed" for index in range(len(gt_boxes))}
        wrong_class = 0
        for match in matching["matches"]:
            gt_index = match["ground_truth_index"]
            pred_index = match["prediction_index"]
            gt_name = EXPECTED_NAMES[int(gt_classes[gt_index])]
            pred_name = EXPECTED_NAMES[int(pred_classes[pred_index])]
            if match["correct_class"]:
                gt_outcomes[gt_index] = "correct_class"
            else:
                gt_outcomes[gt_index] = "wrong_class"
                wrong_class += 1
                confusion[gt_name][pred_name] += 1

        image_missed = 0
        image_correct = 0
        for gt_index, box in enumerate(gt_boxes):
            class_name = EXPECTED_NAMES[int(gt_classes[gt_index])]
            bin_name = size_bin(model_input_box_area(box, record["decoded_size"], image_size))
            outcome = gt_outcomes[gt_index]
            size_counters[bin_name]["all"]["ground_truth"] += 1
            size_counters[bin_name][class_name]["ground_truth"] += 1
            size_counters[bin_name]["all"][outcome] += 1
            size_counters[bin_name][class_name][outcome] += 1
            group_counters[record["source_group"]]["ground_truth"] += 1
            group_counters[record["source_group"]][outcome] += 1
            image_missed += int(outcome == "missed")
            image_correct += int(outcome == "correct_class")

        for pred_index in matching["unmatched_predictions"]:
            class_name = EXPECTED_NAMES[int(pred_classes[pred_index])]
            bin_name = size_bin(
                model_input_box_area(pred_boxes[pred_index], record["decoded_size"], image_size)
            )
            false_positive_counters[bin_name]["all"] += 1
            false_positive_counters[bin_name][class_name] += 1
            group_counters[record["source_group"]]["false_positive"] += 1

        image_rows.append({
            "source_filename": record["source_filename"],
            "source_group": record["source_group"],
            "ground_truth": len(gt_boxes),
            "predictions": len(pred_boxes),
            "correct_class": image_correct,
            "wrong_class": wrong_class,
            "missed": image_missed,
            "false_positive": len(matching["unmatched_predictions"]),
        })

    bins = {}
    for bin_name, minimum, maximum in SIZE_BINS:
        bins[bin_name] = {
            "model_input_area_px_range": [minimum, None if not np.isfinite(maximum) else maximum],
            "ground_truth_outcomes": {
                scope: _counter_payload(size_counters[bin_name][scope])
                for scope in ("all", *EXPECTED_NAMES.values())
            },
            "unmatched_predictions": {
                scope: int(false_positive_counters[bin_name].get(scope, 0))
                for scope in ("all", *EXPECTED_NAMES.values())
            },
        }

    group_rows = []
    for source_group, counter in group_counters.items():
        payload = _counter_payload(counter)
        payload.update({
            "source_group": source_group,
            "false_positive": int(counter.get("false_positive", 0)),
        })
        group_rows.append(payload)
    group_rows.sort(key=lambda row: (
        -(row["missed"] + row["wrong_class"] + row["false_positive"]),
        row["source_group"],
    ))
    image_rows.sort(key=lambda row: (
        -(row["missed"] + row["wrong_class"] + row["false_positive"]),
        row["source_filename"],
    ))

    report = {
        "schema": "roadwork-obstacle-operating-point-failure-diagnostic/1",
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "dataset_yaml": str(dataset_yaml),
        "dataset_yaml_sha256": sha256_file(dataset_yaml),
        "conversion_report": str(conversion_report_path),
        "conversion_report_sha256": sha256_file(conversion_report_path),
        "candidate_evaluation": str(candidate_evaluation_path),
        "candidate_evaluation_sha256": sha256_file(candidate_evaluation_path),
        "validation_images": len(records),
        "ground_truth_instances": sum(len(parse_yolo_polygons(Path(record["label"]))[0]) for record in records),
        "predictions_at_operating_point": total_predictions,
        "parameters": {
            "image_size": image_size,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "box_match_iou": match_iou,
            "max_detections": max_det,
            "device": device,
        },
        "size_definition": (
            "Bounding-box area after aspect-preserving letterbox scaling to the square model input; "
            "bins are <16^2, 16^2-32^2, 32^2-96^2, and >=96^2 pixels."
        ),
        "size_bins": bins,
        "wrong_class_confusion": {
            true_name: {
                predicted_name: int(confusion[true_name].get(predicted_name, 0))
                for predicted_name in EXPECTED_NAMES.values()
                if predicted_name != true_name
            }
            for true_name in EXPECTED_NAMES.values()
        },
        "worst_source_groups": group_rows[:20],
        "worst_images": image_rows[:20],
        "interpretation": (
            "Fixed operating-point, class-agnostic greedy box-IoU diagnostic for data curation. "
            "It is not AP, mask IoU, threshold selection, target-vehicle validation, or safety evidence."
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stratify ROADWork obstacle failures by model-input target size"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--candidate-evaluation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    report = analyze(
        args.model,
        args.dataset,
        args.candidate_evaluation,
        args.output,
        image_size=args.image_size,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        match_iou=args.match_iou,
        max_det=args.max_det,
        device=args.device,
    )
    print(json.dumps({
        "validation_images": report["validation_images"],
        "ground_truth_instances": report["ground_truth_instances"],
        "predictions_at_operating_point": report["predictions_at_operating_point"],
        "size_bins": report["size_bins"],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
