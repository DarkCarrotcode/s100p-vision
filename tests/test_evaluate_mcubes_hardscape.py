from __future__ import annotations

import numpy as np

from tools.evaluate_mcubes_hardscape import confusion, metrics, percentile


def test_confusion_and_metrics() -> None:
    prediction = np.array([[True, True], [False, False]])
    truth = np.array([[True, False], [True, False]])
    result = metrics(confusion(prediction, truth))
    assert result["counts"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["iou"] == 1 / 3
    assert result["f1"] == 0.5
    assert result["non_hardscape_recall"] == 0.5
    assert result["balanced_accuracy"] == 0.5


def test_percentile_uses_linear_interpolation() -> None:
    assert percentile([0.0, 10.0, 20.0], 0.95) == 19.0
