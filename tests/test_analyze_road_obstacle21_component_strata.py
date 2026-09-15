from __future__ import annotations

import pytest

from tools.analyze_road_obstacle21_component_strata import area_bin, summarize_components


def test_area_bins_cover_positive_boundaries() -> None:
    assert area_bin(1) == "tiny_le_256"
    assert area_bin(256) == "tiny_le_256"
    assert area_bin(257) == "small_257_1024"
    assert area_bin(1024) == "small_257_1024"
    assert area_bin(1025) == "medium_1025_4096"
    assert area_bin(4096) == "medium_1025_4096"
    assert area_bin(4097) == "large_gt_4096"
    with pytest.raises(ValueError):
        area_bin(0)


def test_summarize_components_uses_fixed_iou_thresholds() -> None:
    rows = [
        {"area_bin": "tiny_le_256", "area_pixels": 10, "candidate_best_iou": {"a": 0.5}},
        {"area_bin": "tiny_le_256", "area_pixels": 100, "candidate_best_iou": {"a": 0.249}},
    ]
    result = summarize_components(rows, ["a"])["tiny_le_256"]
    assert result["truth_components"] == 2
    assert result["candidates"]["a"] == {
        "touched": 2,
        "recalled_iou_0_25": 1,
        "recalled_iou_0_50": 1,
    }
