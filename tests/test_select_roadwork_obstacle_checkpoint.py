from __future__ import annotations

import pytest

from tools.select_roadwork_obstacle_checkpoint import (
    select_candidate,
    summarize_classes,
)


def _classes(static_mask: float, dynamic_mask: float) -> dict:
    def payload(mask: float) -> dict:
        return {
            "box": {
                "precision": 0.5,
                "recall": 0.5,
                "map50": min(1.0, mask + 0.1),
                "map50_95": mask / 2,
            },
            "mask": {
                "precision": 0.5,
                "recall": mask,
                "map50": mask,
                "map50_95": mask / 2,
            },
        }
    return {
        "static_obstacle": payload(static_mask),
        "dynamic_obstacle": payload(dynamic_mask),
    }


def test_checkpoint_selection_prioritizes_weaker_mask_class() -> None:
    unbalanced = summarize_classes(_classes(0.9, 0.2))
    balanced = summarize_classes(_classes(0.5, 0.5))
    selected = select_candidate([
        {"model": "unbalanced.pt", "selection_metrics": unbalanced},
        {"model": "balanced.pt", "selection_metrics": balanced},
    ])
    assert selected["model"] == "balanced.pt"


def test_checkpoint_summary_rejects_nonfinite_metric() -> None:
    classes = _classes(0.5, 0.5)
    classes["static_obstacle"]["mask"]["map50"] = float("nan")
    with pytest.raises(ValueError, match="finite values"):
        summarize_classes(classes)


def test_checkpoint_summary_requires_exact_class_order() -> None:
    classes = _classes(0.5, 0.5)
    reversed_classes = dict(reversed(list(classes.items())))
    with pytest.raises(ValueError, match="ordered exactly"):
        summarize_classes(reversed_classes)
