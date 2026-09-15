from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from sanitation_vision.vehicle_acceptance import CLASS_NAMES, evaluate_vehicle_acceptance


CATEGORIES = [
    {"id": index + 1, "name": name}
    for index, name in enumerate(CLASS_NAMES)
]
CONDITIONS = ["backlight", "wet", "leaf_pile", "shadow"]


def annotation(
    identifier: int,
    image_id: int,
    category_id: int,
    x: int,
    y: int,
    *,
    distance_m: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": identifier,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [x, y, 8, 8],
        "segmentation": [[x, y, x + 8, y, x + 8, y + 8, x, y + 8]],
    }
    if distance_m is not None:
        row["distance_m"] = distance_m
    return row


def fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    images = [
        {
            "id": index,
            "source_image_id": f"frame-{index}",
            "file_name": f"frame-{index}.png",
            "width": 64,
            "height": 64,
        }
        for index in range(1, 7)
    ]
    annotations = [
        annotation(1, 1, 1, 2, 2, distance_m=2.0),
        annotation(2, 1, 3, 20, 2),
        annotation(3, 2, 2, 2, 2, distance_m=4.0),
        annotation(4, 2, 4, 20, 2),
        annotation(5, 3, 1, 2, 2, distance_m=8.0),
        annotation(6, 3, 3, 20, 2),
        annotation(7, 4, 2, 2, 2, distance_m=2.5),
        annotation(8, 4, 4, 20, 2),
    ]
    truth = {"categories": CATEGORIES, "images": images, "annotations": annotations}
    predictions = {
        "categories": CATEGORIES,
        "images": deepcopy(images),
        "annotations": [{**deepcopy(row), "score": 0.99} for row in annotations],
    }
    capture = {
        "dataset_fingerprint_sha256": "stratified-fixture",
        "dataset_fingerprint_schema": "sanitation-target-capture-fingerprint/2",
        "frames": [
            {
                "image_id": f"frame-{index}",
                "sha256": f"fixture-{index}",
                "capture_group": f"video-{index}",
                "capture_session": f"day-{(index - 1) % 3 + 1}",
                "capture_route": f"route-{(index - 1) % 3 + 1}",
                "conditions": list(CONDITIONS),
            }
            for index in range(1, 7)
        ],
    }
    frozen = {
        "dataset_fingerprint_sha256": "stratified-fixture",
        "frames": [
            {"image_id": f"frame-{index}", "image_sha256": f"fixture-{index}"}
            for index in range(1, 7)
        ],
    }
    return capture, truth, predictions, frozen


def evaluate(
    capture: dict[str, Any],
    truth: dict[str, Any],
    predictions: dict[str, Any],
    frozen: dict[str, Any],
) -> dict[str, Any]:
    return evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=truth,
        prediction_coco=predictions,
        frozen_test=frozen,
        thresholds={name: 0.5 for name in CLASS_NAMES},
        profile="acceptance",
        minimum_test_frames=6,
        minimum_empty_frames=2,
        minimum_dynamic_instances=1,
        minimum_instances_per_class=1,
        minimum_test_capture_groups=6,
        minimum_test_sessions=3,
        minimum_test_routes=3,
        minimum_class_capture_groups=1,
        minimum_condition_frames=6,
        minimum_condition_capture_groups=3,
        minimum_condition_garbage_instances=4,
        minimum_condition_obstacle_instances=4,
        minimum_condition_empty_frames=2,
        minimum_distance_instances=1,
        minimum_distance_capture_groups=1,
        required_metric=0.75,
        minimum_per_class_recall=0.90,
        minimum_condition_precision=0.75,
        minimum_condition_recall=0.90,
        maximum_fp_per_1000_frames=500.0,
        maximum_condition_empty_fp_per_1000_frames=0.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic stratified target-perception gate evidence")
    parser.add_argument("--output", default="output/stratified_acceptance_demo_v3/report.json")
    args = parser.parse_args()
    capture, truth, predictions, frozen = fixture()
    safe = evaluate(capture, truth, predictions, frozen)

    sparse_capture = deepcopy(capture)
    sparse_capture["frames"][-1]["conditions"].remove("shadow")
    sparse_condition = evaluate(sparse_capture, truth, predictions, frozen)

    missing_range_truth = deepcopy(truth)
    next(row for row in missing_range_truth["annotations"] if row["id"] == 5)["distance_m"] = 5.5
    missing_range = evaluate(capture, missing_range_truth, predictions, frozen)

    local_fp_predictions = deepcopy(predictions)
    local_fp_predictions["annotations"].append(
        {**annotation(99, 5, 1, 40, 40), "score": 0.99}
    )
    local_fp = evaluate(capture, truth, local_fp_predictions, frozen)

    single_group_capture = deepcopy(capture)
    for frame in single_group_capture["frames"]:
        frame["capture_group"] = "one-video"
        frame["capture_session"] = "one-day"
        frame["capture_route"] = "one-route"
    single_group = evaluate(single_group_capture, truth, predictions, frozen)

    report = {
        "schema": "sanitation-stratified-acceptance-demo/3",
        "evidence_scope": "fixture",
        "safe": {
            "passed": safe["passed"],
            "test_frames": safe["test_frames"],
            "class_instance_counts": safe["class_instance_counts"],
            "distance_recall": safe["distance_recall"],
            "shadow": safe["condition_slices"]["shadow"],
            "dataset_independence": safe["dataset_independence"],
        },
        "faults": {
            "one_shadow_frame_missing": {
                "passed": sparse_condition["passed"],
                "shadow_frames": sparse_condition["condition_slices"]["shadow"]["frames"],
                "gate": sparse_condition["checks"]["condition_shadow_minimum_frames"],
            },
            "no_6_to_10m_truth": {
                "passed": missing_range["passed"],
                "bucket": missing_range["distance_recall"]["6-10m"],
                "sample_gate": missing_range["checks"]["distance_6-10m_minimum_instances"],
                "recall_gate": missing_range["checks"]["distance_6-10m_recall"],
            },
            "condition_empty_road_false_positive": {
                "passed": local_fp["passed"],
                "global_fp_gate": local_fp["checks"]["garbage_fp_per_1000_frames"],
                "shadow_empty_fp_per_1000": local_fp["condition_slices"]["shadow"][
                    "empty_garbage_fp_per_1000_frames"
                ],
                "condition_gate": local_fp["checks"]["condition_shadow_empty_fp_per_1000_frames"],
            },
            "all_frames_from_one_video": {
                "passed": single_group["passed"],
                "micro_f1": single_group["box_metrics"]["micro"]["f1"],
                "dataset_independence": single_group["dataset_independence"],
                "capture_group_gate": single_group["checks"]["minimum_test_capture_groups"],
                "session_gate": single_group["checks"]["minimum_test_sessions"],
                "route_gate": single_group["checks"]["minimum_test_routes"],
            },
        },
        "checks": {
            "supported_perfect_fixture_passes": safe["passed"],
            "under_supported_condition_rejected": (
                not sparse_condition["passed"]
                and not sparse_condition["checks"]["condition_shadow_minimum_frames"]
            ),
            "missing_distance_bucket_rejected": (
                not missing_range["passed"]
                and not missing_range["checks"]["distance_6-10m_minimum_instances"]
            ),
            "condition_local_false_positive_rejected_even_when_global_gate_passes": (
                not local_fp["passed"]
                and local_fp["checks"]["garbage_fp_per_1000_frames"]
                and not local_fp["checks"]["condition_shadow_empty_fp_per_1000_frames"]
            ),
            "single_video_perfect_score_rejected": (
                not single_group["passed"]
                and single_group["box_metrics"]["micro"]["f1"] == 1.0
                and not single_group["checks"]["minimum_test_capture_groups"]
                and not single_group["checks"]["minimum_test_sessions"]
                and not single_group["checks"]["minimum_test_routes"]
            ),
        },
        "scope": (
            "Compact deterministic metric-gate fixture. Production defaults require much larger samples; "
            "this does not provide target-camera accuracy evidence."
        ),
    }
    report["passed"] = all(report["checks"].values())
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite stratified acceptance report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
