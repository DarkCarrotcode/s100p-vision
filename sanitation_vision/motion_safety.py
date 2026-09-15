from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class MotionSafetyGates:
    minimum_localization_samples: int = 100
    minimum_tracking_samples: int = 100
    minimum_tracking_runs: int = 5
    minimum_dynamic_trials: int = 10
    maximum_localization_p95_m: float = 0.15
    maximum_tracking_p95_m: float = 0.15
    maximum_obstacle_age_p99_s: float = 0.25
    maximum_reaction_p95_s: float = 0.20
    maximum_braking_p95_s: float = 0.50
    maximum_stop_distance_p95_m: float = 0.80


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or positive and result <= 0.0:
        kind = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {kind}")
    return result


def _xy(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    return (_finite(value[0], f"{name}[0]"), _finite(value[1], f"{name}[1]"))


def _signed_xy(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    result = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} coordinates must be finite")
    return result


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty measurement list")
    array = np.asarray(values, dtype=float)
    return {
        "samples": len(values),
        "mean": float(array.mean()),
        "rmse": float(np.sqrt(np.mean(array * array))),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "maximum": float(array.max()),
    }


def _point_segment_distance(
    point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-15:
        raise ValueError("tracking reference segment must have positive length")
    fraction = min(1.0, max(0.0, (
        (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
    ) / length_squared))
    projection = (start[0] + fraction * dx, start[1] + fraction * dy)
    return math.dist(point, projection)


def analyze_motion_safety_trials(
    rows: Iterable[dict[str, Any]],
    *,
    evidence_scope: str,
    gates: MotionSafetyGates | None = None,
) -> dict[str, dict[str, Any]]:
    gates = gates or MotionSafetyGates()
    if evidence_scope not in {"target_vehicle", "synthetic", "development"}:
        raise ValueError("unsupported evidence_scope")
    localization_errors: list[float] = []
    tracking_errors: list[float] = []
    tracking_runs: set[str] = set()
    dynamic_speed: list[float] = []
    obstacle_age: list[float] = []
    reaction_time: list[float] = []
    braking_time: list[float] = []
    stop_distance: list[float] = []
    seen: dict[str, set[str]] = {name: set() for name in ("localization", "tracking", "dynamic_response")}
    for index, row in enumerate(rows):
        kind = str(row.get("type", ""))
        if kind not in seen:
            raise ValueError(f"row {index} has unsupported type {kind!r}")
        identifier_name = "trial_id" if kind == "dynamic_response" else "sample_id"
        identifier = str(row.get(identifier_name, ""))
        if not identifier:
            raise ValueError(f"row {index} is missing {identifier_name}")
        if identifier in seen[kind]:
            raise ValueError(f"duplicate {kind} identifier: {identifier}")
        seen[kind].add(identifier)
        if kind == "localization":
            reference = _signed_xy(row.get("reference_xy_m"), "reference_xy_m")
            estimate = _signed_xy(row.get("estimate_xy_m"), "estimate_xy_m")
            localization_errors.append(math.dist(reference, estimate))
        elif kind == "tracking":
            actual = _signed_xy(row.get("actual_xy_m"), "actual_xy_m")
            segment = row.get("reference_segment_xy_m")
            if not isinstance(segment, (list, tuple)) or len(segment) != 2:
                raise ValueError("reference_segment_xy_m must contain two XY endpoints")
            start = _signed_xy(segment[0], "reference_segment_xy_m[0]")
            end = _signed_xy(segment[1], "reference_segment_xy_m[1]")
            tracking_errors.append(_point_segment_distance(actual, start, end))
            run_id = str(row.get("run_id", ""))
            if not run_id:
                raise ValueError("tracking row is missing run_id")
            tracking_runs.add(run_id)
        else:
            dynamic_speed.append(_finite(
                row.get("maximum_dynamic_obstacle_speed_mps"),
                "maximum_dynamic_obstacle_speed_mps", positive=True,
            ))
            obstacle_age.append(_finite(row.get("obstacle_age_s"), "obstacle_age_s", positive=True))
            reaction_time.append(_finite(row.get("reaction_time_s"), "reaction_time_s"))
            braking_time.append(_finite(row.get("braking_time_s"), "braking_time_s", positive=True))
            stop_distance.append(_finite(row.get("vehicle_stop_distance_m"), "vehicle_stop_distance_m", positive=True))
    if not localization_errors or not tracking_errors or not dynamic_speed:
        raise ValueError("input must contain localization, tracking and dynamic_response measurements")

    localization_metric = _summary(localization_errors)
    tracking_metric = _summary(tracking_errors)
    age_metric = _summary(obstacle_age)
    reaction_metric = _summary(reaction_time)
    braking_metric = _summary(braking_time)
    stop_metric = _summary(stop_distance)
    scope_ok = evidence_scope == "target_vehicle"
    localization_checks = {
        "target_vehicle_evidence": scope_ok,
        "minimum_samples": len(localization_errors) >= gates.minimum_localization_samples,
        "position_error_p95": localization_metric["p95"] <= gates.maximum_localization_p95_m,
    }
    tracking_checks = {
        "target_vehicle_evidence": scope_ok,
        "minimum_samples": len(tracking_errors) >= gates.minimum_tracking_samples,
        "minimum_runs": len(tracking_runs) >= gates.minimum_tracking_runs,
        "cross_track_error_p95": tracking_metric["p95"] <= gates.maximum_tracking_p95_m,
    }
    dynamic_checks = {
        "target_vehicle_evidence": scope_ok,
        "minimum_trials": len(dynamic_speed) >= gates.minimum_dynamic_trials,
        "obstacle_age_p99": age_metric["p99"] <= gates.maximum_obstacle_age_p99_s,
        "reaction_time_p95": reaction_metric["p95"] <= gates.maximum_reaction_p95_s,
        "braking_time_p95": braking_metric["p95"] <= gates.maximum_braking_p95_s,
        "vehicle_stop_distance_p95": stop_metric["p95"] <= gates.maximum_stop_distance_p95_m,
    }
    return {
        "localization": {
            "schema": "sanitation-localization-accuracy/1",
            "evidence_scope": evidence_scope,
            "position_error_m": localization_metric,
            "checks": localization_checks,
            "qualified": all(localization_checks.values()),
        },
        "tracking": {
            "schema": "sanitation-control-tracking-accuracy/1",
            "evidence_scope": evidence_scope,
            "runs": len(tracking_runs),
            "cross_track_error_m": tracking_metric,
            "checks": tracking_checks,
            "qualified": all(tracking_checks.values()),
        },
        "dynamic_response": {
            "schema": "sanitation-dynamic-response/1",
            "evidence_scope": evidence_scope,
            "trials": len(dynamic_speed),
            "maximum_dynamic_obstacle_speed_mps": max(dynamic_speed),
            "maximum_obstacle_age_s": float(age_metric["p99"]),
            "obstacle_age_s": age_metric,
            "reaction_time_s": reaction_metric,
            "braking_time_s": braking_metric,
            "vehicle_stop_distance_m": stop_metric,
            "checks": dynamic_checks,
            "qualified": all(dynamic_checks.values()),
        },
    }

