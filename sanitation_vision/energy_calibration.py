from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np


COEFFICIENT_NAMES = (
    "drive_energy_wh_per_m",
    "turn_energy_wh_per_rad",
    "idle_power_w",
    "cleaner_power_w",
)


@dataclass(frozen=True)
class EnergyTrial:
    trial_id: str
    distance_m: float
    turn_rad: float
    duration_s: float
    cleaning_duration_s: float
    energy_wh: float

    def features(self) -> tuple[float, float, float, float]:
        return (
            self.distance_m,
            self.turn_rad,
            self.duration_s / 3600.0,
            self.cleaning_duration_s / 3600.0,
        )


def integrate_energy_wh(samples: Iterable[dict[str, Any]]) -> float:
    rows = list(samples)
    if len(rows) < 2:
        raise ValueError("at least two BMS samples are required")
    timestamps = [float(row["timestamp_s"]) for row in rows]
    if any(not math.isfinite(value) for value in timestamps) or any(
        right <= left for left, right in zip(timestamps, timestamps[1:])
    ):
        raise ValueError("BMS timestamps must be finite and strictly increasing")

    def power(row: dict[str, Any]) -> float:
        if "power_w" in row:
            value = float(row["power_w"])
        else:
            value = float(row["voltage_v"]) * float(row["current_a"])
        if not math.isfinite(value):
            raise ValueError("BMS power values must be finite")
        return value

    powers = [power(row) for row in rows]
    return sum(
        (right_t - left_t) * (left_p + right_p) / 2.0 / 3600.0
        for left_t, right_t, left_p, right_p in zip(
            timestamps, timestamps[1:], powers, powers[1:]
        )
    )


def parse_trial(row: dict[str, Any]) -> EnergyTrial:
    samples = list(row.get("samples", []))
    duration_s = float(row.get("duration_s", 0.0))
    if duration_s <= 0.0 and len(samples) >= 2:
        duration_s = float(samples[-1]["timestamp_s"]) - float(samples[0]["timestamp_s"])
    energy_wh = float(row["energy_wh"]) if "energy_wh" in row else integrate_energy_wh(samples)
    trial = EnergyTrial(
        trial_id=str(row.get("trial_id", "")),
        distance_m=float(row.get("distance_m", 0.0)),
        turn_rad=math.radians(abs(float(row.get("turn_deg", 0.0)))),
        duration_s=duration_s,
        cleaning_duration_s=float(row.get("cleaning_duration_s", 0.0)),
        energy_wh=energy_wh,
    )
    values = (
        trial.distance_m, trial.turn_rad, trial.duration_s,
        trial.cleaning_duration_s, trial.energy_wh,
    )
    if not trial.trial_id:
        raise ValueError("every energy trial requires trial_id")
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(f"trial {trial.trial_id} contains negative or non-finite values")
    if trial.duration_s <= 0.0:
        raise ValueError(f"trial {trial.trial_id} duration must be positive")
    if trial.cleaning_duration_s > trial.duration_s:
        raise ValueError(f"trial {trial.trial_id} cleaning duration exceeds total duration")
    if trial.energy_wh <= 0.0:
        raise ValueError(f"trial {trial.trial_id} consumed energy must be positive")
    return trial


def nonnegative_least_squares(
    matrix: np.ndarray,
    target: np.ndarray,
    *,
    maximum_iterations: int = 20000,
    tolerance: float = 1e-12,
) -> np.ndarray:
    if matrix.ndim != 2 or target.ndim != 1 or matrix.shape[0] != target.shape[0]:
        raise ValueError("invalid nonnegative least-squares dimensions")
    coefficients = np.zeros(matrix.shape[1], dtype=np.float64)
    residual = target.astype(np.float64).copy()
    column_norms = np.sum(matrix * matrix, axis=0)
    if np.any(column_norms <= 0.0):
        raise ValueError("every energy feature must be excited by at least one calibration trial")
    for _ in range(maximum_iterations):
        maximum_change = 0.0
        for column in range(matrix.shape[1]):
            feature = matrix[:, column]
            residual += feature * coefficients[column]
            updated = max(0.0, float(np.dot(feature, residual) / column_norms[column]))
            residual -= feature * updated
            maximum_change = max(maximum_change, abs(updated - coefficients[column]))
            coefficients[column] = updated
        if maximum_change <= tolerance * max(1.0, float(np.max(coefficients))):
            break
    return coefficients


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - observed
    absolute = np.abs(errors)
    denominator = np.maximum(np.abs(observed), 1e-9)
    total_variation = float(np.sum((observed - observed.mean()) ** 2))
    return {
        "mae_wh": float(np.mean(absolute)),
        "rmse_wh": float(np.sqrt(np.mean(errors * errors))),
        "mape": float(np.mean(absolute / denominator)),
        "maximum_absolute_error_wh": float(np.max(absolute)),
        "r2": 1.0 - float(np.sum(errors * errors)) / total_variation if total_variation > 0.0 else 0.0,
    }


def _matrix(trials: list[EnergyTrial]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([trial.features() for trial in trials], dtype=np.float64),
        np.asarray([trial.energy_wh for trial in trials], dtype=np.float64),
    )


def fit_energy_model(
    calibration_trials: list[EnergyTrial],
    validation_trials: list[EnergyTrial] | None = None,
    *,
    minimum_calibration_trials: int = 8,
    minimum_validation_trials: int = 4,
    maximum_validation_mape: float = 0.15,
    minimum_validation_r2: float = 0.80,
    maximum_design_condition: float = 20.0,
) -> dict[str, Any]:
    if len(calibration_trials) < minimum_calibration_trials:
        raise ValueError(f"at least {minimum_calibration_trials} calibration trials are required")
    identifiers = [trial.trial_id for trial in calibration_trials + (validation_trials or [])]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("energy trial_id values must be unique across calibration and validation")
    matrix, target = _matrix(calibration_trials)
    scales = np.linalg.norm(matrix, axis=0)
    normalized = matrix / np.where(scales > 0.0, scales, 1.0)
    rank = int(np.linalg.matrix_rank(normalized))
    condition = float(np.linalg.cond(normalized))
    if rank < len(COEFFICIENT_NAMES):
        raise ValueError(f"energy trials are not identifiable: normalized design rank {rank}/4")
    coefficients = nonnegative_least_squares(matrix, target)
    predicted = matrix @ coefficients
    training_metrics = regression_metrics(target, predicted)
    validation_metrics = None
    validation_rows: list[dict[str, Any]] = []
    if validation_trials:
        validation_matrix, validation_target = _matrix(validation_trials)
        validation_prediction = validation_matrix @ coefficients
        validation_metrics = regression_metrics(validation_target, validation_prediction)
        validation_rows = [
            {
                "trial_id": trial.trial_id,
                "observed_wh": trial.energy_wh,
                "predicted_wh": float(value),
                "error_wh": float(value - trial.energy_wh),
            }
            for trial, value in zip(validation_trials, validation_prediction)
        ]
    checks = {
        "calibration_trial_count": len(calibration_trials) >= minimum_calibration_trials,
        "identifiable_rank": rank == len(COEFFICIENT_NAMES),
        "design_condition": condition <= maximum_design_condition,
        "coefficients_nonnegative": bool(np.all(coefficients >= 0.0)),
        "validation_trial_count": validation_trials is not None and len(validation_trials) >= minimum_validation_trials,
        "validation_mape": validation_metrics is not None and validation_metrics["mape"] <= maximum_validation_mape,
        "validation_r2": validation_metrics is not None and validation_metrics["r2"] >= minimum_validation_r2,
    }
    return {
        "schema": "sanitation-energy-calibration/1",
        "coefficients": {name: float(value) for name, value in zip(COEFFICIENT_NAMES, coefficients)},
        "calibration": {
            "trials": len(calibration_trials),
            "normalized_design_rank": rank,
            "normalized_design_condition": condition,
            "metrics": training_metrics,
        },
        "validation": {
            "trials": len(validation_trials or []),
            "metrics": validation_metrics,
            "predictions": validation_rows,
        },
        "checks": checks,
        "qualified": all(checks.values()),
        "model": "E_Wh = k_drive*d_m + k_turn*abs(turn_rad) + P_idle*t_h + P_cleaner*t_clean_h",
        "scope": "Cleaner power is incremental above idle. Qualification requires independent validation trials; route-level savings still require repeated paired vehicle runs.",
    }
