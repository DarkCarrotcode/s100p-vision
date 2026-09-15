from __future__ import annotations

import numpy as np
import pytest

from tools.evaluate_lost_and_found_candidate import (
    choose_threshold,
    component_detection_counts,
    metrics_from_counts,
    parse_threshold_grid,
    require_complete_nms_batch,
)


def test_parse_threshold_grid_is_inclusive_and_rejects_bad_range() -> None:
    assert parse_threshold_grid("0.10:0.30:0.10") == [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="requires"):
        parse_threshold_grid("0.5:0.1:0.1")


def test_component_detection_uses_one_to_one_iou_matching() -> None:
    truth = np.zeros((20, 30), dtype=bool)
    truth[2:8, 2:8] = True
    truth[2:8, 15:21] = True
    prediction = np.zeros_like(truth)
    prediction[2:8, 2:21] = True
    counts = component_detection_counts(truth, prediction, 0.25)
    assert counts == {
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "truth_components": 2,
        "predicted_components": 1,
    }
    metrics = metrics_from_counts(counts)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_component_detection_rejects_shape_or_threshold() -> None:
    with pytest.raises(ValueError, match="same-shaped"):
        component_detection_counts(np.zeros((2, 2)), np.zeros((3, 2)), 0.25)
    with pytest.raises(ValueError, match="IoU threshold"):
        component_detection_counts(np.zeros((2, 2)), np.zeros((2, 2)), 0.0)


def test_choose_threshold_prefers_component_f1_before_pixel_iou() -> None:
    rows = [
        {
            "threshold": 0.2,
            "components_iou_0_25": {"f1": 0.6, "recall": 0.8},
            "pixel": {"iou": 0.9, "precision": 0.9},
        },
        {
            "threshold": 0.3,
            "components_iou_0_25": {"f1": 0.7, "recall": 0.7},
            "pixel": {"iou": 0.4, "precision": 0.5},
        },
    ]
    assert choose_threshold(rows)["threshold"] == 0.3


def test_component_evaluation_requires_single_image_nms_batches() -> None:
    assert require_complete_nms_batch(1) == 1
    with pytest.raises(ValueError, match="NMS time limit"):
        require_complete_nms_batch(8)
