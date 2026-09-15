from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools.analyze_roadwork_obstacle_failures import (
    greedy_class_agnostic_match,
    model_input_box_area,
    parse_yolo_polygons,
    size_bin,
)


def test_parse_polygons_and_model_input_size_bins(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text(
        "0 0.10 0.20 0.20 0.20 0.20 0.40 0.10 0.40\n"
        "1 0.50 0.50 0.51 0.50 0.51 0.52 0.50 0.52\n",
        encoding="utf-8",
    )
    boxes, classes = parse_yolo_polygons(label)
    assert classes.tolist() == [0, 1]
    np.testing.assert_allclose(boxes, np.asarray([
        [0.10, 0.20, 0.20, 0.40],
        [0.50, 0.50, 0.51, 0.52],
    ]))
    area = model_input_box_area(boxes[0], [1920, 1080], 640)
    assert area == pytest.approx(4608.0)
    assert size_bin(area) == "medium"
    assert size_bin(15.99**2) == "tiny"
    assert size_bin(16.0**2) == "small"
    assert size_bin(32.0**2) == "medium"
    assert size_bin(96.0**2) == "large"


def test_class_agnostic_matching_separates_confusion_miss_and_false_positive() -> None:
    ground_truth_boxes = np.asarray([
        [0.0, 0.0, 0.2, 0.2],
        [0.4, 0.4, 0.6, 0.6],
        [0.7, 0.7, 0.8, 0.8],
    ])
    ground_truth_classes = np.asarray([0, 1, 0])
    predicted_boxes = np.asarray([
        [0.0, 0.0, 0.2, 0.2],
        [0.4, 0.4, 0.6, 0.6],
        [0.85, 0.85, 0.95, 0.95],
    ])
    predicted_classes = np.asarray([0, 0, 1])
    predicted_confidences = np.asarray([0.8, 0.9, 0.7])
    result = greedy_class_agnostic_match(
        ground_truth_boxes,
        ground_truth_classes,
        predicted_boxes,
        predicted_classes,
        predicted_confidences,
        0.5,
    )
    assert {
        match["ground_truth_index"]: match["correct_class"]
        for match in result["matches"]
    } == {0: True, 1: False}
    assert result["unmatched_ground_truth"] == [2]
    assert result["unmatched_predictions"] == [2]


def test_invalid_polygon_and_matching_threshold_fail_closed(tmp_path: Path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text("0 0.1 0.1 0.1 0.1 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="degenerate"):
        parse_yolo_polygons(label)
    with pytest.raises(ValueError, match="IoU threshold"):
        greedy_class_agnostic_match(
            np.empty((0, 4)), np.empty((0,)), np.empty((0, 4)),
            np.empty((0,)), np.empty((0,)), 0.0,
        )
