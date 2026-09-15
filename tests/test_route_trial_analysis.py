from __future__ import annotations

import numpy as np
import pytest

from sanitation_vision.route_trial_analysis import analyze_paired_route_trials, bootstrap_mean_interval


def pairs() -> list[dict]:
    return [
        {
            "pair_id": f"pair-{index}",
            "order": "baseline_first" if index % 2 == 0 else "candidate_first",
            "baseline": {"energy_wh": 100 + index, "duration_s": 100, "path_length_m": 80, "litter_coverage": 1.0, "safety_passed": True},
            "candidate": {"energy_wh": (100 + index) * 0.90, "duration_s": 90, "path_length_m": 72, "litter_coverage": 1.0, "safety_passed": True},
        }
        for index in range(10)
    ]


def test_paired_safe_faster_ten_percent_savings_qualifies() -> None:
    result = analyze_paired_route_trials(pairs(), bootstrap_repetitions=1000)
    assert result["qualified"]
    assert result["energy_reduction"]["mean"] == pytest.approx(0.10)
    assert result["time_change"]["mean"] == pytest.approx(-0.10)


def test_single_unsafe_run_rejects_candidate() -> None:
    rows = pairs()
    rows[3]["candidate"]["safety_passed"] = False
    result = analyze_paired_route_trials(rows, bootstrap_repetitions=1000)
    assert not result["qualified"]
    assert not result["checks"]["all_runs_safety_passed"]


def test_unbalanced_order_rejects_claim() -> None:
    rows = pairs()
    for row in rows:
        row["order"] = "baseline_first"
    result = analyze_paired_route_trials(rows, bootstrap_repetitions=1000)
    assert not result["checks"]["balanced_execution_order"]


def test_mean_savings_without_ci_support_does_not_qualify() -> None:
    rows = pairs()
    for index, row in enumerate(rows):
        # A single excellent run lifts the mean, while nine zero-savings runs
        # make the confidence lower bound exactly zero.
        row["candidate"]["energy_wh"] = row["baseline"]["energy_wh"] * (0.1 if index == 0 else 1.0)
    result = analyze_paired_route_trials(rows, minimum_energy_reduction=0.05, bootstrap_repetitions=2000)
    assert result["energy_reduction"]["mean"] > 0.05
    assert not result["checks"]["energy_reduction_ci_lower"]
    assert not result["qualified"]


def test_duplicate_pair_id_is_rejected() -> None:
    rows = pairs()
    rows[1]["pair_id"] = rows[0]["pair_id"]
    with pytest.raises(ValueError, match="unique pair_id"):
        analyze_paired_route_trials(rows)


def test_bootstrap_requires_meaningful_repetition_count() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        bootstrap_mean_interval(np.asarray([0.1, 0.2]), 10, 42)


def test_invalid_path_length_is_rejected() -> None:
    rows = pairs()
    rows[0]["candidate"]["path_length_m"] = float("nan")
    with pytest.raises(ValueError, match="path_length_m"):
        analyze_paired_route_trials(rows)
