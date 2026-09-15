from __future__ import annotations

import numpy as np
import pytest

from tools.evaluate_road_obstacle21_candidate import (
    SINGLE_HAZARD_NAMES,
    binary_metrics,
    component_match_counts,
    parse_image_size,
    parse_thresholds,
)


def test_parse_thresholds_requires_both_roles() -> None:
    assert parse_thresholds(["static_obstacle=0.23", "dynamic_obstacle=0.32"]) == {
        "static_obstacle": 0.23,
        "dynamic_obstacle": 0.32,
    }
    with pytest.raises(ValueError, match="missing"):
        parse_thresholds(["static_obstacle=0.23"])


def test_parse_thresholds_supports_explicit_single_hazard_contract() -> None:
    assert parse_thresholds(["road_hazard=0.30"], SINGLE_HAZARD_NAMES) == {
        "road_hazard": 0.30
    }


def test_parse_image_size_supports_square_and_rectangular_contracts() -> None:
    assert parse_image_size("1024") == 1024
    assert parse_image_size("384x1024") == (384, 1024)
    with pytest.raises(ValueError):
        parse_image_size("384x0")


def test_binary_metrics_are_pixel_exact() -> None:
    metrics = binary_metrics(8, 2, 4, 20)
    assert metrics["precision"] == 0.8
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["iou"] == pytest.approx(8 / 14)


def test_component_matching_reports_missed_and_spurious_components() -> None:
    truth = np.zeros((12, 16), dtype=bool)
    truth[2:5, 2:5] = True
    truth[7:10, 10:13] = True
    prediction = np.zeros_like(truth)
    prediction[2:5, 2:5] = True
    prediction[0:2, 13:15] = True
    report = component_match_counts(truth, prediction)
    assert report["truth_components"] == 2
    assert report["predicted_components"] == 2
    assert report["truth_recalled_iou_0_50"] == 1
    assert report["predicted_components_without_truth_overlap"] == 1
