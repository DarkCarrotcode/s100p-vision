from __future__ import annotations

import numpy as np
import pytest

from tools.select_roadwork_obstacle_operating_point import (
    _threshold_grid,
    class_threshold_curve,
    select_best_f1,
    select_recall_constrained,
    validate_thresholds,
)


def _frame() -> dict:
    return {
        "ground_truth_boxes": np.asarray([
            [0.0, 0.0, 0.2, 0.2],
            [0.4, 0.4, 0.6, 0.6],
            [0.7, 0.7, 0.9, 0.9],
        ]),
        "ground_truth_classes": np.asarray([0, 0, 1]),
        "predicted_boxes": np.asarray([
            [0.0, 0.0, 0.2, 0.2],
            [0.4, 0.4, 0.6, 0.6],
            [0.2, 0.7, 0.3, 0.8],
            [0.7, 0.7, 0.9, 0.9],
        ]),
        "predicted_classes": np.asarray([0, 0, 0, 1]),
        "predicted_confidences": np.asarray([0.9, 0.4, 0.3, 0.45]),
    }


def test_class_curve_and_profiles_are_class_specific() -> None:
    thresholds = [0.25, 0.35, 0.50]
    curve = class_threshold_curve([_frame()], 0, thresholds, match_iou=0.5)
    assert [(row["true_positive"], row["false_positive"], row["false_negative"])
            for row in curve] == [(2, 1, 0), (2, 0, 0), (1, 0, 1)]
    assert select_best_f1(curve)["confidence"] == 0.35
    constrained = select_recall_constrained(curve, 1.0)
    assert constrained is not None
    assert constrained["confidence"] == 0.35

    dynamic = class_threshold_curve([_frame()], 1, thresholds, match_iou=0.5)
    assert dynamic[1]["true_positive"] == 1
    assert dynamic[2]["true_positive"] == 0
    assert select_recall_constrained(dynamic, 1.0)["confidence"] == 0.35


def test_unmet_recall_constraint_is_explicit() -> None:
    frame = _frame()
    frame["predicted_boxes"] = np.empty((0, 4))
    frame["predicted_classes"] = np.empty((0,), dtype=np.int64)
    frame["predicted_confidences"] = np.empty((0,))
    curve = class_threshold_curve([frame], 1, [0.1, 0.2], match_iou=0.5)
    assert select_recall_constrained(curve, 0.5) is None


def test_threshold_validation_and_grid_fail_closed() -> None:
    assert _threshold_grid(0.01, 0.05, 0.02) == [0.01, 0.03, 0.05]
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_thresholds([0.2, 0.1])
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_thresholds([0.1, 0.1])
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        validate_thresholds([0.0])
    with pytest.raises(ValueError, match="grid"):
        _threshold_grid(0.5, 0.4, 0.1)
