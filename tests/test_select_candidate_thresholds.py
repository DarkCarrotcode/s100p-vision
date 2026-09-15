import pytest

from tools.select_candidate_thresholds import select_threshold


def test_selects_best_f1_among_recall_feasible_points() -> None:
    curve = [
        {"threshold": 0.1, "precision": 0.4, "recall": 0.9, "f1": 0.55},
        {"threshold": 0.2, "precision": 0.7, "recall": 0.7, "f1": 0.70},
        {"threshold": 0.3, "precision": 0.9, "recall": 0.4, "f1": 0.55},
    ]
    selected, met, _ = select_threshold(curve, minimum_recall=0.5)
    assert met is True
    assert selected["threshold"] == 0.2


def test_unmet_recall_keeps_maximum_recall_for_diagnosis() -> None:
    curve = [
        {"threshold": 0.1, "precision": 0.2, "recall": 0.4, "f1": 0.27},
        {"threshold": 0.2, "precision": 0.8, "recall": 0.3, "f1": 0.44},
    ]
    selected, met, reason = select_threshold(curve, minimum_recall=0.5)
    assert met is False
    assert selected["threshold"] == 0.1
    assert "unmet" in reason


def test_rejects_empty_curve() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        select_threshold([], minimum_recall=0.5)
