from tools.evaluate_candidate_fixed_thresholds import micro_metrics


def test_micro_metrics_sums_confusion_counts() -> None:
    result = micro_metrics({
        "a": {"tp": 2, "fp": 1, "fn": 2},
        "b": {"tp": 3, "fp": 4, "fn": 1},
    })
    assert result["tp"] == 5
    assert result["fp"] == 5
    assert result["fn"] == 3
    assert result["precision"] == 0.5
    assert result["recall"] == 0.625
    assert result["f1"] == 2 * 0.5 * 0.625 / 1.125
