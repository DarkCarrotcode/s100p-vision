from __future__ import annotations

import numpy as np
import pytest

from tools.evaluate_goose_leaf_external import confusion, metrics, platform_for_sequence


def test_external_leaf_metrics_use_pixel_micro_counts() -> None:
    truth = np.array([[1, 1], [0, 0]], dtype=bool)
    prediction = np.array([[1, 0], [1, 0]], dtype=bool)
    result = metrics(confusion(prediction, truth))
    assert result["counts"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["f1"] == 0.5


def test_external_leaf_platform_is_explicitly_limited() -> None:
    assert platform_for_sequence("alice_scenario02") == "alice"
    assert platform_for_sequence("spot_scenario03") == "spot"
    with pytest.raises(ValueError, match="unsupported"):
        platform_for_sequence("unknown_scenario")
