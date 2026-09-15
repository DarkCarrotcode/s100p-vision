from __future__ import annotations

import pytest

from tools.select_lost_and_found_checkpoint import select_final, shortlist


def row(name: str, map50: float, recall: float, component_f1: float = 0.0) -> dict:
    return {
        "model": name,
        "validation_mask": {"map50": map50, "recall": recall, "map50_95": map50 / 2},
        "selected": {
            "components_iou_0_25": {"f1": component_f1, "recall": recall},
            "pixel": {"iou": map50},
        },
    }


def test_shortlist_uses_validation_mask_map50() -> None:
    selected = shortlist([row("a", 0.2, 0.9), row("b", 0.5, 0.4)], 1)
    assert [item["model"] for item in selected] == ["b"]


def test_final_selection_prioritizes_component_f1() -> None:
    selected = select_final([row("a", 0.9, 0.9, 0.2), row("b", 0.4, 0.6, 0.7)])
    assert selected["model"] == "b"


def test_shortlist_rejects_zero_limit() -> None:
    with pytest.raises(ValueError, match="positive"):
        shortlist([row("a", 0.2, 0.2)], 0)
