from __future__ import annotations

from copy import deepcopy

import pytest

from sanitation_vision.vehicle_acceptance import evaluate_vehicle_acceptance, polygon_iou


CATEGORIES = [
    {"id": 1, "name": "litter"},
    {"id": 2, "name": "leaf"},
    {"id": 3, "name": "static_obstacle"},
    {"id": 4, "name": "dynamic_obstacle"},
]


def annotation(identifier: int, image_id: int, category_id: int, box: list[int], distance: float | None = None) -> dict:
    x, y, width, height = box
    row = {
        "id": identifier,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": box,
        "segmentation": [[x, y, x + width, y, x + width, y + height, x, y + height]],
    }
    if distance is not None:
        row["distance_m"] = distance
    return row


def perfect_fixture() -> tuple[dict, dict, dict, dict]:
    images = [
        {"id": 1, "source_image_id": "frame-1", "file_name": "frame-1.png", "width": 64, "height": 64},
        {"id": 2, "source_image_id": "frame-2", "file_name": "frame-2.png", "width": 64, "height": 64},
    ]
    annotations = [
        annotation(1, 1, 1, [2, 2, 8, 8], 2.0),
        annotation(2, 1, 2, [14, 2, 10, 8], 4.0),
        annotation(3, 1, 3, [28, 2, 8, 16]),
        annotation(4, 1, 4, [42, 2, 8, 16]),
    ]
    ground_truth = {"categories": CATEGORIES, "images": images, "annotations": annotations}
    predictions = {
        "info": {"capture_dataset_fingerprint_sha256": "fixture"},
        "categories": CATEGORIES,
        "images": deepcopy(images),
        "annotations": [{**deepcopy(row), "score": 0.99} for row in annotations],
    }
    capture = {
        "dataset_fingerprint_sha256": "fixture",
        "dataset_fingerprint_schema": "sanitation-target-capture-fingerprint/2",
        "capture": {"conditions": ["backlight", "wet", "leaf_pile", "shadow"]},
        "frames": [
            {
                "image_id": "frame-1", "sha256": "a", "capture_group": "group-1",
                "capture_session": "session-1", "capture_route": "route-1",
            },
            {
                "image_id": "frame-2", "sha256": "b", "capture_group": "group-2",
                "capture_session": "session-2", "capture_route": "route-2",
            },
        ],
    }
    frozen = {
        "dataset_fingerprint_sha256": "fixture",
        "frames": [
            {"image_id": "frame-1", "image_sha256": "a"},
            {"image_id": "frame-2", "image_sha256": "b"},
        ],
    }
    return capture, ground_truth, predictions, frozen


def evaluate(capture: dict, truth: dict, predictions: dict, frozen: dict, **kwargs) -> dict:
    return evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="smoke",
        required_conditions=(),
        **kwargs,
    )


def test_perfect_predictions_pass_smoke_and_report_distance_and_empty_frames() -> None:
    result = evaluate(*perfect_fixture())
    assert result["passed"]
    assert result["box_metrics"]["garbage_micro"]["f1"] == 1.0
    assert result["leaf_mask_metrics"]["f1"] == 1.0
    assert result["obstacle_pixel_metrics"]["combined_obstacle"]["iou"] == 1.0
    assert result["distance_recall"]["0-3m"]["recall"] == 1.0
    assert result["distance_recall"]["3-6m"]["recall"] == 1.0
    assert result["empty_garbage_frames"] == 1


def test_missing_leaf_prediction_fails_garbage_and_mask_gates() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    predictions["annotations"] = [row for row in predictions["annotations"] if row["category_id"] != 2]
    result = evaluate(capture, truth, predictions, frozen)
    assert not result["passed"]
    assert not result["checks"]["garbage_recall"]
    assert not result["checks"]["leaf_mask_recall"]


def test_low_score_false_positive_is_removed_by_frozen_threshold() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    predictions["annotations"].append(
        {**annotation(99, 2, 1, [20, 20, 8, 8]), "score": 0.49}
    )
    result = evaluate(capture, truth, predictions, frozen)
    assert result["passed"]
    assert result["false_positives"]["empty_road_count"] == 0


def test_acceptance_rejects_tiny_unproven_dataset() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
    )
    assert not result["passed"]
    assert not result["checks"]["minimum_test_frames"]
    assert not result["checks"]["minimum_dynamic_instances"]


def test_complete_small_fixture_can_pass_relaxed_strict_profile() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
        minimum_test_frames=2,
        minimum_empty_frames=1,
        minimum_dynamic_instances=1,
        minimum_instances_per_class=1,
        minimum_test_capture_groups=2,
        minimum_test_sessions=2,
        minimum_test_routes=2,
        minimum_class_capture_groups=1,
        minimum_condition_frames=2,
        minimum_condition_capture_groups=2,
        minimum_condition_garbage_instances=2,
        minimum_condition_obstacle_instances=2,
        minimum_condition_empty_frames=1,
        minimum_distance_instances=1,
        minimum_distance_capture_groups=1,
        required_distance_buckets=("0-3m", "3-6m"),
    )
    assert result["passed"]
    assert all(result["checks"].values())
    assert result["schema"] == "sanitation-target-vehicle-acceptance/2"
    assert result["class_instance_counts"] == {
        "litter": 1,
        "leaf": 1,
        "static_obstacle": 1,
        "dynamic_obstacle": 1,
    }


def relaxed_acceptance(**overrides) -> dict:
    arguments = {
        "minimum_test_frames": 2,
        "minimum_empty_frames": 1,
        "minimum_dynamic_instances": 1,
        "minimum_instances_per_class": 1,
        "minimum_test_capture_groups": 2,
        "minimum_test_sessions": 2,
        "minimum_test_routes": 2,
        "minimum_class_capture_groups": 1,
        "minimum_condition_frames": 2,
        "minimum_condition_capture_groups": 2,
        "minimum_condition_garbage_instances": 2,
        "minimum_condition_obstacle_instances": 2,
        "minimum_condition_empty_frames": 1,
        "minimum_distance_instances": 1,
        "minimum_distance_capture_groups": 1,
        "required_distance_buckets": ("0-3m", "3-6m"),
    }
    arguments.update(overrides)
    capture, truth, predictions, frozen = perfect_fixture()
    return evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
        **arguments,
    )


def test_acceptance_rejects_under_supported_condition_slice() -> None:
    result = relaxed_acceptance(minimum_condition_frames=3)
    assert not result["passed"]
    assert not result["checks"]["condition_backlight_minimum_frames"]
    assert result["condition_slices"]["backlight"]["frames"] == 2


def test_many_frames_from_one_capture_group_do_not_prove_independence() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    for frame in capture["frames"]:
        frame["capture_group"] = "same-video"
        frame["capture_session"] = "same-day"
        frame["capture_route"] = "same-route"
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
        minimum_test_frames=2,
        minimum_empty_frames=1,
        minimum_dynamic_instances=1,
        minimum_instances_per_class=1,
        minimum_test_capture_groups=2,
        minimum_test_sessions=2,
        minimum_test_routes=2,
        minimum_class_capture_groups=1,
        minimum_condition_frames=2,
        minimum_condition_capture_groups=1,
        minimum_condition_garbage_instances=2,
        minimum_condition_obstacle_instances=2,
        minimum_condition_empty_frames=1,
        minimum_distance_instances=1,
        minimum_distance_capture_groups=1,
        required_distance_buckets=("0-3m", "3-6m"),
    )
    assert not result["passed"]
    assert result["box_metrics"]["micro"]["f1"] == 1.0
    assert not result["checks"]["minimum_test_capture_groups"]
    assert not result["checks"]["minimum_test_sessions"]
    assert not result["checks"]["minimum_test_routes"]


def test_acceptance_rejects_fingerprint_that_does_not_bind_capture_provenance() -> None:
    capture, _, _, _ = perfect_fixture()
    capture.pop("dataset_fingerprint_schema")
    # Replace only the capture so every metric remains perfect and all support counts stay sufficient.
    _, truth, predictions, frozen = perfect_fixture()
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
        minimum_test_frames=2,
        minimum_empty_frames=1,
        minimum_dynamic_instances=1,
        minimum_instances_per_class=1,
        minimum_test_capture_groups=2,
        minimum_test_sessions=2,
        minimum_test_routes=2,
        minimum_class_capture_groups=1,
        minimum_condition_frames=2,
        minimum_condition_capture_groups=2,
        minimum_condition_garbage_instances=2,
        minimum_condition_obstacle_instances=2,
        minimum_condition_empty_frames=1,
        minimum_distance_instances=1,
        minimum_distance_capture_groups=1,
        required_distance_buckets=("0-3m", "3-6m"),
    )
    assert not result["passed"]
    assert not result["checks"]["capture_fingerprint_covers_provenance"]


def test_acceptance_requires_supported_operating_distance_buckets() -> None:
    result = relaxed_acceptance(required_distance_buckets=("0-3m", "3-6m", "6-10m"))
    assert not result["passed"]
    assert not result["checks"]["distance_6-10m_minimum_instances"]
    assert not result["checks"]["distance_6-10m_recall"]
    assert result["distance_recall"]["6-10m"]["ground_truth"] == 0


def test_condition_empty_road_false_positive_has_its_own_gate() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    predictions["annotations"].append({**annotation(99, 2, 1, [20, 20, 8, 8]), "score": 0.99})
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="acceptance",
        minimum_test_frames=2,
        minimum_empty_frames=1,
        minimum_dynamic_instances=1,
        minimum_instances_per_class=1,
        minimum_test_capture_groups=2,
        minimum_test_sessions=2,
        minimum_test_routes=2,
        minimum_class_capture_groups=1,
        minimum_condition_frames=2,
        minimum_condition_capture_groups=2,
        minimum_condition_garbage_instances=2,
        minimum_condition_obstacle_instances=2,
        minimum_condition_empty_frames=1,
        minimum_distance_instances=1,
        minimum_distance_capture_groups=1,
        required_distance_buckets=("0-3m", "3-6m"),
        required_metric=0.60,
        minimum_condition_precision=0.60,
        maximum_fp_per_1000_frames=1000.0,
        maximum_condition_empty_fp_per_1000_frames=0.0,
    )
    assert not result["passed"]
    assert result["checks"]["garbage_fp_per_1000_frames"]
    assert not result["checks"]["condition_wet_empty_fp_per_1000_frames"]
    assert result["condition_slices"]["wet"]["empty_garbage_fp_per_1000_frames"] == 1000.0


def test_polygon_iou_uses_shape_not_only_box() -> None:
    left = {
        "bbox_xyxy": [0, 0, 10, 10], "width": 20, "height": 20,
        "polygons": [[0, 0, 10, 0, 0, 10]],
    }
    right = {
        "bbox_xyxy": [0, 0, 10, 10], "width": 20, "height": 20,
        "polygons": [[10, 10, 10, 0, 0, 10]],
    }
    assert polygon_iou(left, right) < 0.5


def test_threshold_taxonomy_must_be_complete() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    with pytest.raises(ValueError, match="thresholds must contain exactly"):
        evaluate_vehicle_acceptance(
            capture=capture,
            ground_truth_coco=truth,
            prediction_coco=predictions,
            frozen_test=frozen,
            thresholds={"litter": 0.5},
            profile="smoke",
            required_conditions=(),
        )


def test_invalid_stratified_requirements_are_rejected() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    with pytest.raises(ValueError, match="required distance buckets"):
        evaluate_vehicle_acceptance(
            capture=capture,
            ground_truth_coco=truth,
            prediction_coco=predictions,
            frozen_test=frozen,
            thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
            required_distance_buckets=("unknown",),
        )
    with pytest.raises(ValueError, match="between zero and one"):
        evaluate_vehicle_acceptance(
            capture=capture,
            ground_truth_coco=truth,
            prediction_coco=predictions,
            frozen_test=frozen,
            thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
            minimum_condition_recall=1.1,
        )


def test_frame_conditions_do_not_inherit_union_of_other_videos() -> None:
    capture, truth, predictions, frozen = perfect_fixture()
    capture["capture"]["conditions"] = ["backlight", "wet"]
    capture["frames"][0]["conditions"] = ["wet"]
    capture["frames"][1]["conditions"] = ["dry"]
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={"litter": 0.5, "leaf": 0.5, "static_obstacle": 0.5, "dynamic_obstacle": 0.5},
        profile="smoke",
        required_conditions=("wet", "backlight"),
    )
    assert result["condition_slices"]["wet"]["frames"] == 1
    assert result["condition_slices"]["backlight"]["frames"] == 0
