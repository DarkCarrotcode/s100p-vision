from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from .evaluation import bbox_iou


CLASS_NAMES = ("litter", "leaf", "static_obstacle", "dynamic_obstacle")
GARBAGE_CLASSES = {"litter", "leaf"}
OBSTACLE_CLASSES = {"static_obstacle", "dynamic_obstacle"}
DISTANCE_BUCKETS = ("0-3m", "3-6m", "6-10m", ">10m")
CAPTURE_FINGERPRINT_SCHEMA = "sanitation-target-capture-fingerprint/2"


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def metrics(self) -> dict[str, float | int]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


def _polygons(annotation: dict[str, Any]) -> list[list[float]]:
    value = annotation.get("segmentation", [])
    if isinstance(value, dict):
        raise ValueError("COCO RLE segmentation is unsupported; export reviewed polygon coordinates")
    polygons = []
    for polygon in value or []:
        values = [float(item) for item in polygon]
        if len(values) >= 6 and len(values) % 2 == 0:
            polygons.append(values)
    return polygons


def _bbox_xyxy(annotation: dict[str, Any], polygons: list[list[float]]) -> list[float]:
    if "bbox" in annotation:
        x, y, width, height = (float(value) for value in annotation["bbox"])
        return [x, y, x + width, y + height]
    coordinates = [value for polygon in polygons for value in polygon]
    if not coordinates:
        raise ValueError(f"annotation {annotation.get('id')} has neither bbox nor polygon")
    xs, ys = coordinates[0::2], coordinates[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_coco(coco: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    categories = {int(row["id"]): str(row["name"]) for row in coco.get("categories", [])}
    if set(categories.values()) != set(CLASS_NAMES):
        raise ValueError(f"COCO categories must be exactly {CLASS_NAMES}")
    images: dict[int, dict[str, Any]] = {}
    source_images: dict[str, dict[str, Any]] = {}
    for image in coco.get("images", []):
        numeric_id = int(image["id"])
        source_id = str(image.get("source_image_id", image.get("file_name", numeric_id)))
        if numeric_id in images or source_id in source_images:
            raise ValueError(f"duplicate COCO image identity: {source_id}")
        normalized = {
            **image,
            "source_image_id": source_id,
            "width": int(image["width"]),
            "height": int(image["height"]),
        }
        images[numeric_id] = normalized
        source_images[source_id] = normalized
    records: list[dict[str, Any]] = []
    for annotation in coco.get("annotations", []):
        image = images.get(int(annotation["image_id"]))
        if image is None:
            raise ValueError(f"annotation {annotation.get('id')} references an unknown image")
        label = categories.get(int(annotation["category_id"]))
        if label is None:
            raise ValueError(f"annotation {annotation.get('id')} references an unknown category")
        polygons = _polygons(annotation)
        records.append(
            {
                "annotation_id": annotation.get("id"),
                "image_id": image["source_image_id"],
                "label": label,
                "bbox_xyxy": _bbox_xyxy(annotation, polygons),
                "polygons": polygons,
                "score": float(annotation.get("score", 1.0)),
                "distance_m": annotation.get("distance_m"),
                "width": image["width"],
                "height": image["height"],
            }
        )
    return source_images, records


def polygon_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    if not a["polygons"] or not b["polygons"]:
        return 0.0
    left = max(0, math.floor(min(a["bbox_xyxy"][0], b["bbox_xyxy"][0])))
    top = max(0, math.floor(min(a["bbox_xyxy"][1], b["bbox_xyxy"][1])))
    right = min(int(a["width"]), math.ceil(max(a["bbox_xyxy"][2], b["bbox_xyxy"][2])))
    bottom = min(int(a["height"]), math.ceil(max(a["bbox_xyxy"][3], b["bbox_xyxy"][3])))
    if right <= left or bottom <= top:
        return 0.0

    def render(record: dict[str, Any]) -> np.ndarray:
        image = Image.new("1", (right - left, bottom - top), 0)
        draw = ImageDraw.Draw(image)
        for polygon in record["polygons"]:
            points = [(polygon[index] - left, polygon[index + 1] - top) for index in range(0, len(polygon), 2)]
            draw.polygon(points, fill=1)
        return np.asarray(image, dtype=bool)

    mask_a, mask_b = render(a), render(b)
    intersection = int(np.count_nonzero(mask_a & mask_b))
    union = int(np.count_nonzero(mask_a | mask_b))
    return intersection / union if union else 0.0


def match_instances(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    overlap: Callable[[dict[str, Any], dict[str, Any]], float],
    threshold: float,
) -> tuple[dict[str, Any], set[Any]]:
    truth_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    prediction_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ground_truth:
        truth_by_key[(row["image_id"], row["label"])].append(row)
    for row in predictions:
        prediction_by_key[(row["image_id"], row["label"])].append(row)
    per_class = {name: Counts() for name in CLASS_NAMES}
    matched_truth_ids: set[Any] = set()
    for key in set(truth_by_key) | set(prediction_by_key):
        truths = truth_by_key[key]
        matched_indices: set[int] = set()
        for prediction in sorted(prediction_by_key[key], key=lambda row: row["score"], reverse=True):
            candidates = [
                (overlap(prediction, truth), index)
                for index, truth in enumerate(truths)
                if index not in matched_indices
            ]
            best_overlap, best_index = max(candidates, default=(0.0, -1))
            if best_overlap >= threshold:
                matched_indices.add(best_index)
                matched_truth_ids.add(truths[best_index]["annotation_id"])
                per_class[key[1]].tp += 1
            else:
                per_class[key[1]].fp += 1
        per_class[key[1]].fn += len(truths) - len(matched_indices)
    total = Counts()
    for counts in per_class.values():
        total.add(counts)
    garbage = Counts()
    for name in GARBAGE_CLASSES:
        garbage.add(per_class[name])
    obstacles = Counts()
    for name in OBSTACLE_CLASSES:
        obstacles.add(per_class[name])
    return {
        "threshold": threshold,
        "micro": total.metrics(),
        "garbage_micro": garbage.metrics(),
        "obstacle_micro": obstacles.metrics(),
        "per_class": {name: per_class[name].metrics() for name in CLASS_NAMES},
    }, matched_truth_ids


def _render_union(records: list[dict[str, Any]], width: int, height: int) -> np.ndarray:
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for record in records:
        for polygon in record["polygons"]:
            draw.polygon([(polygon[index], polygon[index + 1]) for index in range(0, len(polygon), 2)], fill=1)
    return np.asarray(image, dtype=bool)


def _pixel_metrics(counts: list[int]) -> dict[str, float | int]:
    tp, fp, fn = counts
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn, "precision": precision, "recall": recall, "iou": iou, "f1": f1}


def evaluate_obstacle_pixels(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    images: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    totals = {name: [0, 0, 0] for name in (*OBSTACLE_CLASSES, "combined_obstacle")}
    by_image_truth: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_image_prediction: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ground_truth:
        if row["label"] in OBSTACLE_CLASSES:
            by_image_truth[(row["image_id"], row["label"])].append(row)
    for row in predictions:
        if row["label"] in OBSTACLE_CLASSES:
            by_image_prediction[(row["image_id"], row["label"])].append(row)
    for image_id, metadata in images.items():
        width, height = int(metadata["width"]), int(metadata["height"])
        truth_combined = np.zeros((height, width), dtype=bool)
        prediction_combined = np.zeros((height, width), dtype=bool)
        for label in OBSTACLE_CLASSES:
            truth = _render_union(by_image_truth[(image_id, label)], width, height)
            prediction = _render_union(by_image_prediction[(image_id, label)], width, height)
            truth_combined |= truth
            prediction_combined |= prediction
            totals[label][0] += int(np.count_nonzero(truth & prediction))
            totals[label][1] += int(np.count_nonzero(~truth & prediction))
            totals[label][2] += int(np.count_nonzero(truth & ~prediction))
        totals["combined_obstacle"][0] += int(np.count_nonzero(truth_combined & prediction_combined))
        totals["combined_obstacle"][1] += int(np.count_nonzero(~truth_combined & prediction_combined))
        totals["combined_obstacle"][2] += int(np.count_nonzero(truth_combined & ~prediction_combined))
    return {name: _pixel_metrics(counts) for name, counts in totals.items()}


def _distance_bucket(distance: float) -> str:
    if distance < 3.0:
        return "0-3m"
    if distance < 6.0:
        return "3-6m"
    if distance <= 10.0:
        return "6-10m"
    return ">10m"


def evaluate_vehicle_acceptance(
    *,
    capture: dict[str, Any],
    ground_truth_coco: dict[str, Any],
    prediction_coco: dict[str, Any],
    frozen_test: dict[str, Any],
    thresholds: dict[str, float],
    profile: str = "acceptance",
    required_conditions: tuple[str, ...] = ("backlight", "wet", "leaf_pile", "shadow"),
    minimum_test_frames: int = 1000,
    minimum_empty_frames: int = 100,
    minimum_dynamic_instances: int = 100,
    minimum_instances_per_class: int = 100,
    minimum_test_capture_groups: int = 10,
    minimum_test_sessions: int = 3,
    minimum_test_routes: int = 3,
    minimum_class_capture_groups: int = 3,
    minimum_condition_frames: int = 50,
    minimum_condition_capture_groups: int = 3,
    minimum_condition_garbage_instances: int = 20,
    minimum_condition_obstacle_instances: int = 10,
    minimum_condition_empty_frames: int = 10,
    minimum_distance_instances: int = 50,
    minimum_distance_capture_groups: int = 3,
    required_distance_buckets: tuple[str, ...] = ("0-3m", "3-6m", "6-10m"),
    required_metric: float = 0.95,
    minimum_per_class_recall: float = 0.90,
    minimum_condition_precision: float = 0.90,
    minimum_condition_recall: float = 0.90,
    minimum_obstacle_iou: float = 0.50,
    maximum_fp_per_1000_frames: float = 50.0,
    maximum_condition_empty_fp_per_1000_frames: float = 50.0,
    bbox_iou_threshold: float = 0.50,
    mask_iou_threshold: float = 0.50,
    provenance_valid: bool = True,
    thresholds_frozen_on_validation: bool = True,
) -> dict[str, Any]:
    if set(thresholds) != set(CLASS_NAMES):
        raise ValueError(f"thresholds must contain exactly {CLASS_NAMES}")
    count_limits = {
        "minimum_test_frames": minimum_test_frames,
        "minimum_empty_frames": minimum_empty_frames,
        "minimum_dynamic_instances": minimum_dynamic_instances,
        "minimum_instances_per_class": minimum_instances_per_class,
        "minimum_test_capture_groups": minimum_test_capture_groups,
        "minimum_test_sessions": minimum_test_sessions,
        "minimum_test_routes": minimum_test_routes,
        "minimum_class_capture_groups": minimum_class_capture_groups,
        "minimum_condition_frames": minimum_condition_frames,
        "minimum_condition_capture_groups": minimum_condition_capture_groups,
        "minimum_condition_garbage_instances": minimum_condition_garbage_instances,
        "minimum_condition_obstacle_instances": minimum_condition_obstacle_instances,
        "minimum_condition_empty_frames": minimum_condition_empty_frames,
        "minimum_distance_instances": minimum_distance_instances,
        "minimum_distance_capture_groups": minimum_distance_capture_groups,
    }
    if any(value < 0 for value in count_limits.values()):
        raise ValueError("all minimum sample counts must be nonnegative")
    probability_limits = {
        "required_metric": required_metric,
        "minimum_per_class_recall": minimum_per_class_recall,
        "minimum_condition_precision": minimum_condition_precision,
        "minimum_condition_recall": minimum_condition_recall,
        "minimum_obstacle_iou": minimum_obstacle_iou,
        "bbox_iou_threshold": bbox_iou_threshold,
        "mask_iou_threshold": mask_iou_threshold,
    }
    if any(not 0.0 <= value <= 1.0 for value in probability_limits.values()):
        raise ValueError("all metric and IoU requirements must be between zero and one")
    if maximum_fp_per_1000_frames < 0.0 or maximum_condition_empty_fp_per_1000_frames < 0.0:
        raise ValueError("false-positive limits must be nonnegative")
    if not set(required_distance_buckets) <= set(DISTANCE_BUCKETS):
        raise ValueError(f"required distance buckets must be selected from {DISTANCE_BUCKETS}")
    truth_images_all, truth_all = normalize_coco(ground_truth_coco)
    prediction_images_all, prediction_all = normalize_coco(prediction_coco)
    test_ids = {str(row["image_id"]) for row in frozen_test.get("frames", [])}
    if not test_ids:
        raise ValueError("frozen_test contains no frames")
    if not test_ids <= set(truth_images_all):
        raise ValueError("frozen test images are missing from ground truth COCO")
    truth_images = {image_id: truth_images_all[image_id] for image_id in test_ids}
    ground_truth_exact_test_set = set(truth_images_all) == test_ids
    truth = [row for row in truth_all if row["image_id"] in test_ids]
    predictions = [
        row for row in prediction_all
        if row["image_id"] in test_ids and row["score"] >= thresholds[row["label"]]
    ]
    prediction_ids = set(prediction_images_all)
    predictions_exact_test_set = prediction_ids == test_ids
    frame_by_id = {str(row["image_id"]): row for row in capture.get("frames", [])}
    global_capture = capture.get("capture", {})

    def provenance_value(image_id: str, frame_key: str, global_key: str) -> str:
        frame = frame_by_id.get(image_id, {})
        return str(frame.get(frame_key, global_capture.get(global_key, ""))).strip()

    capture_group_by_image = {
        image_id: provenance_value(image_id, "capture_group", "capture_group")
        for image_id in test_ids
    }
    session_by_image = {
        image_id: provenance_value(image_id, "capture_session", "session")
        for image_id in test_ids
    }
    route_by_image = {
        image_id: provenance_value(image_id, "capture_route", "route")
        for image_id in test_ids
    }
    capture_provenance_complete = all(
        capture_group_by_image[image_id]
        and session_by_image[image_id]
        and route_by_image[image_id]
        for image_id in test_ids
    )
    capture_fingerprint_covers_provenance = (
        capture.get("dataset_fingerprint_schema") == CAPTURE_FINGERPRINT_SCHEMA
    )

    box_metrics, matched_box_ids = match_instances(
        truth,
        predictions,
        lambda prediction, target: bbox_iou(prediction["bbox_xyxy"], target["bbox_xyxy"]),
        bbox_iou_threshold,
    )
    leaf_truth = [row for row in truth if row["label"] == "leaf"]
    leaf_predictions = [row for row in predictions if row["label"] == "leaf"]
    leaf_mask_metrics, _ = match_instances(leaf_truth, leaf_predictions, polygon_iou, mask_iou_threshold)
    obstacle_pixels = evaluate_obstacle_pixels(truth, predictions, truth_images)

    distance_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    garbage_truth = [row for row in truth if row["label"] in GARBAGE_CLASSES]
    missing_distance = 0
    for row in garbage_truth:
        if row["distance_m"] is None:
            missing_distance += 1
            continue
        bucket = _distance_bucket(float(row["distance_m"]))
        distance_counts[bucket][0] += 1
        distance_counts[bucket][1] += int(row["annotation_id"] in matched_box_ids)
    distance_metrics = {
        bucket: {
            "ground_truth": values[0],
            "matched": values[1],
            "recall": values[1] / values[0] if values[0] else None,
            "capture_groups": len(
                {
                    capture_group_by_image[row["image_id"]]
                    for row in garbage_truth
                    if row["distance_m"] is not None
                    and _distance_bucket(float(row["distance_m"])) == bucket
                    and capture_group_by_image[row["image_id"]]
                }
            ),
        }
        for bucket in DISTANCE_BUCKETS
        for values in (distance_counts[bucket],)
    }

    global_conditions = set(str(value) for value in capture.get("capture", {}).get("conditions", []))
    conditions_by_image: dict[str, set[str]] = {}
    for image_id in test_ids:
        frame = frame_by_id.get(image_id, {})
        frame_conditions = frame.get("conditions")
        conditions_by_image[image_id] = (
            set(str(value) for value in frame_conditions)
            if isinstance(frame_conditions, list) and frame_conditions
            else set(global_conditions)
        ) | set(str(value) for value in frame.get("quality_flags", []))
    condition_metrics: dict[str, Any] = {}
    for condition in required_conditions:
        image_ids = {image_id for image_id, values in conditions_by_image.items() if condition in values}
        condition_truth = [row for row in truth if row["image_id"] in image_ids]
        condition_predictions = [row for row in predictions if row["image_id"] in image_ids]
        metrics, _ = match_instances(
            condition_truth,
            condition_predictions,
            lambda prediction, target: bbox_iou(prediction["bbox_xyxy"], target["bbox_xyxy"]),
            bbox_iou_threshold,
        )
        condition_garbage_truth = [row for row in condition_truth if row["label"] in GARBAGE_CLASSES]
        condition_obstacle_truth = [row for row in condition_truth if row["label"] in OBSTACLE_CLASSES]
        condition_garbage_predictions = [
            row for row in condition_predictions if row["label"] in GARBAGE_CLASSES
        ]
        condition_garbage_images = {row["image_id"] for row in condition_garbage_truth}
        condition_empty_ids = image_ids - condition_garbage_images
        condition_empty_fp = sum(
            row["image_id"] in condition_empty_ids for row in condition_garbage_predictions
        )
        condition_empty_fp_rate = (
            condition_empty_fp / len(condition_empty_ids) * 1000.0
            if condition_empty_ids
            else None
        )
        condition_obstacle_pixels = evaluate_obstacle_pixels(
            condition_truth,
            condition_predictions,
            {image_id: truth_images[image_id] for image_id in image_ids},
        )
        condition_metrics[condition] = {
            "frames": len(image_ids),
            "capture_groups": len(
                {capture_group_by_image[image_id] for image_id in image_ids if capture_group_by_image[image_id]}
            ),
            "garbage_instances": len(condition_garbage_truth),
            "obstacle_instances": len(condition_obstacle_truth),
            "empty_garbage_frames": len(condition_empty_ids),
            "empty_garbage_false_positives": condition_empty_fp,
            "empty_garbage_fp_per_1000_frames": condition_empty_fp_rate,
            "box_metrics": metrics,
            "obstacle_pixel_metrics": condition_obstacle_pixels,
        }

    garbage_predictions = [row for row in predictions if row["label"] in GARBAGE_CLASSES]
    truth_garbage_images = {row["image_id"] for row in garbage_truth}
    empty_image_ids = test_ids - truth_garbage_images
    empty_false_positives = sum(row["image_id"] in empty_image_ids for row in garbage_predictions)
    garbage_fp_per_1000 = box_metrics["garbage_micro"]["fp"] / len(test_ids) * 1000.0
    empty_fp_per_1000 = empty_false_positives / len(empty_image_ids) * 1000.0 if empty_image_ids else None
    dynamic_instances = sum(row["label"] == "dynamic_obstacle" for row in truth)
    class_instances = {
        name: sum(row["label"] == name for row in truth)
        for name in CLASS_NAMES
    }
    class_capture_groups = {
        name: len(
            {
                capture_group_by_image[row["image_id"]]
                for row in truth
                if row["label"] == name and capture_group_by_image[row["image_id"]]
            }
        )
        for name in CLASS_NAMES
    }
    test_capture_groups = {value for value in capture_group_by_image.values() if value}
    test_sessions = {value for value in session_by_image.values() if value}
    test_routes = {value for value in route_by_image.values() if value}

    checks = {
        "garbage_precision": box_metrics["garbage_micro"]["precision"] >= required_metric,
        "garbage_recall": box_metrics["garbage_micro"]["recall"] >= required_metric,
        "garbage_f1": box_metrics["garbage_micro"]["f1"] >= required_metric,
        "litter_recall": box_metrics["per_class"]["litter"]["recall"] >= minimum_per_class_recall,
        "leaf_recall": box_metrics["per_class"]["leaf"]["recall"] >= minimum_per_class_recall,
        "leaf_mask_precision": leaf_mask_metrics["per_class"]["leaf"]["precision"] >= required_metric,
        "leaf_mask_recall": leaf_mask_metrics["per_class"]["leaf"]["recall"] >= required_metric,
        "leaf_mask_f1": leaf_mask_metrics["per_class"]["leaf"]["f1"] >= required_metric,
        "combined_obstacle_iou": obstacle_pixels["combined_obstacle"]["iou"] >= minimum_obstacle_iou,
        "static_obstacle_recall": box_metrics["per_class"]["static_obstacle"]["recall"] >= minimum_per_class_recall,
        "dynamic_obstacle_recall": box_metrics["per_class"]["dynamic_obstacle"]["recall"] >= minimum_per_class_recall,
        "garbage_fp_per_1000_frames": garbage_fp_per_1000 <= maximum_fp_per_1000_frames,
        "empty_road_fp_per_1000_frames": empty_fp_per_1000 is not None and empty_fp_per_1000 <= maximum_fp_per_1000_frames,
    }
    if profile == "acceptance":
        checks.update(
            {
                "release_provenance": provenance_valid,
                "thresholds_frozen_on_validation": thresholds_frozen_on_validation,
                "predictions_exact_test_set": predictions_exact_test_set,
                "ground_truth_exact_test_set": ground_truth_exact_test_set,
                "minimum_test_frames": len(test_ids) >= minimum_test_frames,
                "minimum_empty_frames": len(empty_image_ids) >= minimum_empty_frames,
                "minimum_dynamic_instances": dynamic_instances >= minimum_dynamic_instances,
                "capture_provenance_complete": capture_provenance_complete,
                "capture_fingerprint_covers_provenance": capture_fingerprint_covers_provenance,
                "minimum_test_capture_groups": len(test_capture_groups) >= minimum_test_capture_groups,
                "minimum_test_sessions": len(test_sessions) >= minimum_test_sessions,
                "minimum_test_routes": len(test_routes) >= minimum_test_routes,
                **{
                    f"minimum_{name}_instances": count >= minimum_instances_per_class
                    for name, count in class_instances.items()
                },
                **{
                    f"minimum_{name}_capture_groups": class_capture_groups[name]
                    >= minimum_class_capture_groups
                    for name in CLASS_NAMES
                },
                "garbage_distance_complete": missing_distance == 0 and bool(garbage_truth),
            }
        )
        for bucket in required_distance_buckets:
            metric = distance_metrics[bucket]
            checks[f"distance_{bucket}_minimum_instances"] = (
                metric["ground_truth"] >= minimum_distance_instances
            )
            checks[f"distance_{bucket}_minimum_capture_groups"] = (
                metric["capture_groups"] >= minimum_distance_capture_groups
            )
            checks[f"distance_{bucket}_recall"] = (
                metric["recall"] is not None and metric["recall"] >= minimum_condition_recall
            )
        for condition in required_conditions:
            metric = condition_metrics[condition]
            garbage_metric = metric["box_metrics"]["garbage_micro"]
            obstacle_metric = metric["box_metrics"]["obstacle_micro"]
            empty_fp_rate = metric["empty_garbage_fp_per_1000_frames"]
            checks.update(
                {
                    f"condition_{condition}_minimum_frames": metric["frames"] >= minimum_condition_frames,
                    f"condition_{condition}_minimum_capture_groups": (
                        metric["capture_groups"] >= minimum_condition_capture_groups
                    ),
                    f"condition_{condition}_minimum_garbage_instances": (
                        metric["garbage_instances"] >= minimum_condition_garbage_instances
                    ),
                    f"condition_{condition}_minimum_obstacle_instances": (
                        metric["obstacle_instances"] >= minimum_condition_obstacle_instances
                    ),
                    f"condition_{condition}_minimum_empty_frames": (
                        metric["empty_garbage_frames"] >= minimum_condition_empty_frames
                    ),
                    f"condition_{condition}_garbage_precision": (
                        garbage_metric["precision"] >= minimum_condition_precision
                    ),
                    f"condition_{condition}_garbage_recall": (
                        garbage_metric["recall"] >= minimum_condition_recall
                    ),
                    f"condition_{condition}_obstacle_recall": (
                        obstacle_metric["recall"] >= minimum_condition_recall
                    ),
                    f"condition_{condition}_obstacle_iou": (
                        metric["obstacle_pixel_metrics"]["combined_obstacle"]["iou"]
                        >= minimum_obstacle_iou
                    ),
                    f"condition_{condition}_empty_fp_per_1000_frames": (
                        empty_fp_rate is not None
                        and empty_fp_rate <= maximum_condition_empty_fp_per_1000_frames
                    ),
                }
            )

    return {
        "schema": "sanitation-target-vehicle-acceptance/2",
        "profile": profile,
        "dataset_fingerprint_sha256": capture.get("dataset_fingerprint_sha256"),
        "test_frames": len(test_ids),
        "empty_garbage_frames": len(empty_image_ids),
        "dynamic_obstacle_instances": dynamic_instances,
        "class_instance_counts": class_instances,
        "class_capture_group_counts": class_capture_groups,
        "dataset_independence": {
            "capture_provenance_complete": capture_provenance_complete,
            "fingerprint_covers_provenance": capture_fingerprint_covers_provenance,
            "capture_groups": len(test_capture_groups),
            "sessions": len(test_sessions),
            "routes": len(test_routes),
            "capture_group_ids": sorted(test_capture_groups),
            "session_ids": sorted(test_sessions),
            "route_ids": sorted(test_routes),
        },
        "required_distance_buckets": list(required_distance_buckets),
        "thresholds": thresholds,
        "acceptance_requirements": {
            "minimum_test_frames": minimum_test_frames,
            "minimum_empty_frames": minimum_empty_frames,
            "minimum_dynamic_instances": minimum_dynamic_instances,
            "minimum_instances_per_class": minimum_instances_per_class,
            "minimum_test_capture_groups": minimum_test_capture_groups,
            "minimum_test_sessions": minimum_test_sessions,
            "minimum_test_routes": minimum_test_routes,
            "minimum_class_capture_groups": minimum_class_capture_groups,
            "minimum_condition_frames": minimum_condition_frames,
            "minimum_condition_capture_groups": minimum_condition_capture_groups,
            "minimum_condition_garbage_instances": minimum_condition_garbage_instances,
            "minimum_condition_obstacle_instances": minimum_condition_obstacle_instances,
            "minimum_condition_empty_frames": minimum_condition_empty_frames,
            "minimum_distance_instances": minimum_distance_instances,
            "minimum_distance_capture_groups": minimum_distance_capture_groups,
            "required_distance_buckets": list(required_distance_buckets),
            "required_metric": required_metric,
            "minimum_per_class_recall": minimum_per_class_recall,
            "minimum_condition_precision": minimum_condition_precision,
            "minimum_condition_recall": minimum_condition_recall,
            "minimum_obstacle_iou": minimum_obstacle_iou,
            "maximum_fp_per_1000_frames": maximum_fp_per_1000_frames,
            "maximum_condition_empty_fp_per_1000_frames": (
                maximum_condition_empty_fp_per_1000_frames
            ),
        },
        "box_metrics": box_metrics,
        "leaf_mask_metrics": leaf_mask_metrics["per_class"]["leaf"],
        "obstacle_pixel_metrics": obstacle_pixels,
        "distance_recall": distance_metrics,
        "missing_garbage_distance_annotations": missing_distance,
        "condition_slices": condition_metrics,
        "false_positives": {
            "garbage_per_1000_test_frames": garbage_fp_per_1000,
            "empty_road_count": empty_false_positives,
            "empty_road_per_1000_frames": empty_fp_per_1000,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "scope": (
            "Frozen target-camera perception acceptance. Obstacle pixels evaluate image-space semantic occupancy; "
            "projected-map geometry, vehicle localization and collision safety require separate synchronized truth."
        ),
    }
