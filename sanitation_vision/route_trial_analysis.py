from __future__ import annotations

import math
from typing import Any

import numpy as np

from .energy_calibration import integrate_energy_wh


def _energy(row: dict[str, Any]) -> float:
    value = float(row["energy_wh"]) if "energy_wh" in row else integrate_energy_wh(row.get("samples", []))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("each route run requires positive finite energy_wh or valid BMS samples")
    return value


def _run(row: dict[str, Any]) -> dict[str, Any]:
    duration = float(row["duration_s"])
    coverage = float(row["litter_coverage"])
    path_length = float(row.get("path_length_m", 0.0))
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("route run duration_s must be positive and finite")
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
        raise ValueError("route run litter_coverage must be in [0, 1]")
    if not math.isfinite(path_length) or path_length < 0.0:
        raise ValueError("route run path_length_m must be nonnegative and finite")
    return {
        "energy_wh": _energy(row),
        "duration_s": duration,
        "path_length_m": path_length,
        "litter_coverage": coverage,
        "safety_passed": bool(row.get("safety_passed", False)),
    }


def bootstrap_mean_interval(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    if repetitions < 100:
        raise ValueError("at least 100 bootstrap repetitions are required")
    generator = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        sample = generator.choice(values, size=len(values), replace=True)
        means[index] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze_paired_route_trials(
    pairs: list[dict[str, Any]],
    *,
    minimum_pairs: int = 10,
    minimum_energy_reduction: float = 0.05,
    maximum_time_increase: float = 0.0,
    minimum_litter_coverage: float = 0.95,
    maximum_coverage_drop: float = 0.01,
    minimum_order_fraction: float = 0.40,
    bootstrap_repetitions: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    if not pairs:
        raise ValueError("paired route trial list is empty")
    if minimum_pairs < 2:
        raise ValueError("minimum_pairs must be at least 2")
    if not 0.0 <= minimum_energy_reduction < 1.0:
        raise ValueError("minimum_energy_reduction must be in [0, 1)")
    if not -1.0 < maximum_time_increase < 1.0:
        raise ValueError("maximum_time_increase must be in (-1, 1)")
    if not 0.0 <= minimum_litter_coverage <= 1.0:
        raise ValueError("minimum_litter_coverage must be in [0, 1]")
    if not 0.0 <= maximum_coverage_drop <= 1.0:
        raise ValueError("maximum_coverage_drop must be in [0, 1]")
    if not 0.0 <= minimum_order_fraction <= 0.5:
        raise ValueError("minimum_order_fraction must be in [0, 0.5]")
    pair_ids = [str(row.get("pair_id", "")) for row in pairs]
    if any(not value for value in pair_ids) or len(pair_ids) != len(set(pair_ids)):
        raise ValueError("every paired trial requires a unique pair_id")
    parsed: list[dict[str, Any]] = []
    for row in pairs:
        order = str(row.get("order", ""))
        if order not in {"baseline_first", "candidate_first"}:
            raise ValueError("pair order must be baseline_first or candidate_first")
        baseline, candidate = _run(row["baseline"]), _run(row["candidate"])
        parsed.append({
            "pair_id": str(row["pair_id"]),
            "order": order,
            "baseline": baseline,
            "candidate": candidate,
            "energy_reduction": (baseline["energy_wh"] - candidate["energy_wh"]) / baseline["energy_wh"],
            "time_change": (candidate["duration_s"] - baseline["duration_s"]) / baseline["duration_s"],
            "coverage_change": candidate["litter_coverage"] - baseline["litter_coverage"],
        })
    energy_reduction = np.asarray([row["energy_reduction"] for row in parsed])
    time_change = np.asarray([row["time_change"] for row in parsed])
    coverage_change = np.asarray([row["coverage_change"] for row in parsed])
    lower, upper = bootstrap_mean_interval(energy_reduction, bootstrap_repetitions, seed)
    baseline_first = sum(row["order"] == "baseline_first" for row in parsed)
    candidate_first = len(parsed) - baseline_first
    smaller_order_fraction = min(baseline_first, candidate_first) / len(parsed)
    checks = {
        "minimum_pairs": len(parsed) >= minimum_pairs,
        "balanced_execution_order": smaller_order_fraction >= minimum_order_fraction,
        "all_runs_safety_passed": all(row[side]["safety_passed"] for row in parsed for side in ("baseline", "candidate")),
        "all_runs_minimum_coverage": all(row[side]["litter_coverage"] >= minimum_litter_coverage for row in parsed for side in ("baseline", "candidate")),
        "coverage_not_degraded": float(np.min(coverage_change)) >= -maximum_coverage_drop,
        "mean_energy_reduction": float(np.mean(energy_reduction)) >= minimum_energy_reduction,
        "energy_reduction_ci_lower": lower >= minimum_energy_reduction,
        "mean_time_increase": float(np.mean(time_change)) <= maximum_time_increase,
    }
    return {
        "schema": "sanitation-paired-route-trials/1",
        "pairs": len(parsed),
        "order": {
            "baseline_first": baseline_first,
            "candidate_first": candidate_first,
            "smaller_fraction": smaller_order_fraction,
        },
        "energy_reduction": {
            "mean": float(np.mean(energy_reduction)),
            "median": float(np.median(energy_reduction)),
            "minimum": float(np.min(energy_reduction)),
            "maximum": float(np.max(energy_reduction)),
            "bootstrap_95_percent_ci_mean": [lower, upper],
        },
        "time_change": {
            "mean": float(np.mean(time_change)),
            "median": float(np.median(time_change)),
            "minimum": float(np.min(time_change)),
            "maximum": float(np.max(time_change)),
        },
        "coverage_change": {
            "mean": float(np.mean(coverage_change)),
            "minimum": float(np.min(coverage_change)),
        },
        "checks": checks,
        "qualified": all(checks.values()),
        "pair_results": parsed,
        "scope": "Paired route-level evidence. Pair conditions and litter/obstacle layouts must be fixed independently; BMS calibration and physical safety logs remain auditable inputs.",
    }
