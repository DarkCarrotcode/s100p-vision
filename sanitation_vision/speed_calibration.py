from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .cleaning_outcome import (
    ALLOWED_CLEANING_MATERIALS,
    ALLOWED_CLEANING_SURFACE_CONDITIONS,
)
from .deployment_evidence import canonical_sha256, is_sha256, sha256_file


MOTION_PROFILE_SCHEMA = "sanitation-motion-profile-calibration/2"


@dataclass(frozen=True)
class SpeedCalibrationGates:
    minimum_speed_step_trials: int = 10
    minimum_cleaning_trials_per_speed: int = 6
    minimum_presented_items_per_speed: int = 100
    minimum_cleaning_materials_per_speed: int = 3
    minimum_surface_conditions_per_speed: int = 2
    minimum_presented_items_per_material: int = 20
    minimum_presented_items_per_surface_condition: int = 20
    minimum_presented_items_per_material_surface: int = 10
    maximum_latency_p95_s: float = 0.30
    minimum_deceleration_p05_mps2: float = 0.40
    minimum_pickup_rate: float = 0.95


MOTION_PROFILE_LIMITS = asdict(SpeedCalibrationGates())


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or positive and result <= 0.0:
        adjective = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {adjective}")
    return result


def _validate_gates(gates: SpeedCalibrationGates) -> None:
    integer_names = (
        "minimum_speed_step_trials",
        "minimum_cleaning_trials_per_speed",
        "minimum_presented_items_per_speed",
        "minimum_cleaning_materials_per_speed",
        "minimum_surface_conditions_per_speed",
        "minimum_presented_items_per_material",
        "minimum_presented_items_per_surface_condition",
        "minimum_presented_items_per_material_surface",
    )
    if any(
        not isinstance(getattr(gates, name), int)
        or isinstance(getattr(gates, name), bool)
        or getattr(gates, name) < 1
        for name in integer_names
    ):
        raise ValueError("motion-profile count and support gates must be positive")
    for name in (
        "maximum_latency_p95_s", "minimum_deceleration_p05_mps2", "minimum_pickup_rate",
    ):
        value = getattr(gates, name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{name} must be numeric")
    _finite(gates.maximum_latency_p95_s, "maximum_latency_p95_s", positive=True)
    _finite(gates.minimum_deceleration_p05_mps2, "minimum_deceleration_p05_mps2", positive=True)
    if not 0.0 < gates.minimum_pickup_rate <= 1.0:
        raise ValueError("minimum_pickup_rate must lie in (0, 1]")


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "samples": len(values),
        "minimum": float(array.min()),
        "p05": float(np.percentile(array, 5)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(array.max()),
        "mean": float(array.mean()),
    }


def _pickup_rows(
    trials: list[dict[str, Any]], key_names: tuple[str, ...]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for trial in trials:
        key = tuple(str(trial[name]) for name in key_names)
        groups.setdefault(key, []).append(trial)
    result: list[dict[str, Any]] = []
    for key, members in sorted(groups.items()):
        presented = sum(int(row["presented_items"]) for row in members)
        collected = sum(int(row["collected_items"]) for row in members)
        row: dict[str, Any] = {
            name: value for name, value in zip(key_names, key)
        }
        row.update({
            "trials": len(members),
            "presented_items": presented,
            "collected_items": collected,
            "pickup_rate": collected / presented,
        })
        result.append(row)
    return result


def analyze_speed_and_cleaning_trials(
    rows: Iterable[dict[str, Any]],
    *,
    evidence_scope: str,
    gates: SpeedCalibrationGates | None = None,
) -> dict[str, Any]:
    """Derive conservative motion and cleaning limits from stratified trials.

    A cleaning speed must pass globally and independently for every observed
    material, surface condition, and material-by-surface cell. The full
    material-by-surface Cartesian product is required, so pooled success cannot
    hide a failed or untested operating stratum.
    """
    if evidence_scope not in {"target_vehicle", "development", "synthetic"}:
        raise ValueError("unsupported evidence_scope")
    gates = gates or SpeedCalibrationGates()
    _validate_gates(gates)

    identifiers: set[str] = set()
    latencies: list[float] = []
    decelerations: list[float] = []
    speed_steps: list[dict[str, float | str]] = []
    cleaning_groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} must be an object")
        kind = str(row.get("type", ""))
        if kind not in {"speed_step", "cleaning_trial"}:
            raise ValueError(f"row {index} has unsupported type {kind!r}")
        trial_id = str(row.get("trial_id", "")).strip()
        if not trial_id:
            raise ValueError(f"row {index} is missing trial_id")
        if trial_id in identifiers:
            raise ValueError(f"duplicate trial_id: {trial_id}")
        identifiers.add(trial_id)
        if kind == "speed_step":
            initial = _finite(row.get("initial_speed_mps"), "initial_speed_mps", positive=True)
            target = _finite(row.get("target_speed_mps"), "target_speed_mps")
            if target >= initial:
                raise ValueError("speed_step target_speed_mps must be below initial_speed_mps")
            latency = _finite(row.get("command_latency_s"), "command_latency_s")
            deceleration = _finite(
                row.get("achieved_deceleration_mps2"),
                "achieved_deceleration_mps2", positive=True,
            )
            latencies.append(latency)
            decelerations.append(deceleration)
            speed_steps.append({
                "trial_id": trial_id,
                "initial_speed_mps": initial,
                "target_speed_mps": target,
                "command_latency_s": latency,
                "achieved_deceleration_mps2": deceleration,
            })
            continue

        setting = str(row.get("speed_setting_id", "")).strip()
        if not setting:
            raise ValueError("cleaning_trial is missing speed_setting_id")
        speed = _finite(row.get("speed_mps"), "speed_mps", positive=True)
        presented = int(row.get("presented_items", 0))
        collected = int(row.get("collected_items", -1))
        if presented <= 0 or collected < 0 or collected > presented:
            raise ValueError("cleaning item counts must satisfy 0 <= collected <= presented and presented > 0")
        material = str(row.get("material", "")).strip().casefold()
        condition = str(row.get("surface_condition", "")).strip().casefold()
        if material not in ALLOWED_CLEANING_MATERIALS:
            raise ValueError("cleaning_trial uses an unsupported material")
        if condition not in ALLOWED_CLEANING_SURFACE_CONDITIONS:
            raise ValueError("cleaning_trial uses an unsupported surface_condition")
        cleaning_groups.setdefault((setting, speed), []).append({
            "trial_id": trial_id,
            "presented_items": presented,
            "collected_items": collected,
            "material": material,
            "surface_condition": condition,
        })
    if not latencies or not cleaning_groups:
        raise ValueError("input must contain speed_step and cleaning_trial rows")

    latency_metric = _summary(latencies)
    deceleration_metric = _summary(decelerations)
    speed_checks = {
        "target_vehicle_evidence": evidence_scope == "target_vehicle",
        "minimum_trials": len(latencies) >= gates.minimum_speed_step_trials,
        "latency_p95": latency_metric["p95"] <= gates.maximum_latency_p95_s,
        "deceleration_p05": deceleration_metric["p05"] >= gates.minimum_deceleration_p05_mps2,
    }
    cleaning_results = []
    for (setting, speed), trials in sorted(cleaning_groups.items(), key=lambda item: item[0][1]):
        presented = sum(int(trial["presented_items"]) for trial in trials)
        collected = sum(int(trial["collected_items"]) for trial in trials)
        materials = sorted({str(trial["material"]) for trial in trials})
        conditions = sorted({str(trial["surface_condition"]) for trial in trials})
        material_results = _pickup_rows(trials, ("material",))
        condition_results = _pickup_rows(trials, ("surface_condition",))
        stratum_results = _pickup_rows(trials, ("material", "surface_condition"))
        pickup_rate = collected / presented
        expected_strata = {(material, condition) for material in materials for condition in conditions}
        observed_strata = {
            (row["material"], row["surface_condition"]) for row in stratum_results
        }
        checks = {
            "target_vehicle_evidence": evidence_scope == "target_vehicle",
            "minimum_trials": len(trials) >= gates.minimum_cleaning_trials_per_speed,
            "minimum_presented_items": presented >= gates.minimum_presented_items_per_speed,
            "minimum_materials": len(materials) >= gates.minimum_cleaning_materials_per_speed,
            "minimum_surface_conditions": len(conditions) >= gates.minimum_surface_conditions_per_speed,
            "pickup_rate": pickup_rate >= gates.minimum_pickup_rate,
            "material_support": all(
                row["presented_items"] >= gates.minimum_presented_items_per_material
                for row in material_results
            ),
            "material_pickup_rate": all(
                row["pickup_rate"] >= gates.minimum_pickup_rate for row in material_results
            ),
            "surface_condition_support": all(
                row["presented_items"] >= gates.minimum_presented_items_per_surface_condition
                for row in condition_results
            ),
            "surface_condition_pickup_rate": all(
                row["pickup_rate"] >= gates.minimum_pickup_rate for row in condition_results
            ),
            "complete_material_surface_factorial": observed_strata == expected_strata,
            "material_surface_support": all(
                row["presented_items"] >= gates.minimum_presented_items_per_material_surface
                for row in stratum_results
            ),
            "material_surface_pickup_rate": all(
                row["pickup_rate"] >= gates.minimum_pickup_rate for row in stratum_results
            ),
        }
        cleaning_results.append({
            "speed_setting_id": setting,
            "speed_mps": speed,
            "trials": len(trials),
            "presented_items": presented,
            "collected_items": collected,
            "pickup_rate": pickup_rate,
            "materials": materials,
            "surface_conditions": conditions,
            "material_results": material_results,
            "surface_condition_results": condition_results,
            "material_surface_results": stratum_results,
            "checks": checks,
            "qualified": all(checks.values()),
        })
    qualified_speeds = [row["speed_mps"] for row in cleaning_results if row["qualified"]]
    cleaning_limit = max(qualified_speeds) if qualified_speeds else None
    checks = {
        "speed_transition_qualified": all(speed_checks.values()),
        "effective_cleaning_speed_found": cleaning_limit is not None,
    }
    qualified = all(checks.values())
    return {
        "schema": MOTION_PROFILE_SCHEMA,
        "evidence_scope": evidence_scope,
        "gates": asdict(gates),
        "speed_transition": {
            "trials": len(speed_steps),
            "command_latency_s": latency_metric,
            "achieved_deceleration_mps2": deceleration_metric,
            "conservative_command_latency_s": latency_metric["p95"],
            "conservative_deceleration_mps2": deceleration_metric["p05"],
            "checks": speed_checks,
            "qualified": all(speed_checks.values()),
        },
        "cleaning": {
            "speed_settings": cleaning_results,
            "qualified_cleaning_speed_limit_mps": cleaning_limit,
        },
        "planner_limits": None if not qualified else {
            "cautious_deceleration_mps2": deceleration_metric["p05"],
            "speed_command_latency_s": latency_metric["p95"],
            "cleaning_speed_mps": cleaning_limit,
        },
        "checks": checks,
        "qualified": qualified,
        "scope": (
            "The cleaning speed is the highest tested setting meeting pooled, per-material, "
            "per-surface, and every material-by-surface pickup/support gate over a complete "
            "factorial. It does not set collision-stop distance."
        ),
    }


def target_motion_gates(gates: Any) -> SpeedCalibrationGates:
    if not isinstance(gates, dict) or set(gates) != set(MOTION_PROFILE_LIMITS):
        raise ValueError("motion-profile gates are incomplete or contain unsupported fields")
    try:
        parsed = SpeedCalibrationGates(**gates)
    except TypeError as exc:
        raise ValueError("motion-profile gates are invalid") from exc
    _validate_gates(parsed)
    for name, production in MOTION_PROFILE_LIMITS.items():
        actual = getattr(parsed, name)
        weakened = actual > production if name == "maximum_latency_p95_s" else actual < production
        if weakened:
            raise ValueError(f"motion-profile target gate is weaker than production: {name}")
    return parsed


def validate_target_motion_profile(
    payload: Any,
    *,
    report_path: Path | None = None,
    verify_sources: bool = True,
) -> dict[str, Any]:
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == MOTION_PROFILE_SCHEMA
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("qualified") is True
        and isinstance(payload.get("planner_limits"), dict)
        and isinstance(payload.get("checks"), dict)
        and payload["checks"]
        and all(value is True for value in payload["checks"].values())
    ):
        raise ValueError("motion-profile report is not qualified target-vehicle evidence")
    gates = target_motion_gates(payload.get("gates"))
    reference = payload.get("input")
    if not (
        isinstance(reference, dict)
        and isinstance(reference.get("path"), str)
        and reference["path"]
        and is_sha256(reference.get("sha256"))
    ):
        raise ValueError("motion-profile input reference is invalid")
    source = Path(reference["path"])
    if not source.is_absolute() and report_path is not None:
        source = report_path.resolve().parent / source
    source = source.resolve()
    if verify_sources and (
        not source.is_file() or sha256_file(source) != reference["sha256"].lower()
    ):
        raise ValueError("motion-profile input is missing or changed")
    if not source.is_file():
        raise ValueError("motion-profile input is unavailable for replay")
    try:
        rows = [
            json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError("motion-profile input cannot be read") from exc
    reproduced = analyze_speed_and_cleaning_trials(
        rows, evidence_scope="target_vehicle", gates=gates,
    )
    for name in (
        "schema", "evidence_scope", "gates", "speed_transition", "cleaning",
        "planner_limits", "checks", "qualified", "scope",
    ):
        if reproduced[name] != payload.get(name):
            raise ValueError(f"motion-profile {name} differs from source evidence")
    report_id = payload.get("report_id")
    if not is_sha256(report_id) or report_id != canonical_sha256({
        key: value for key, value in payload.items() if key != "report_id"
    }):
        raise ValueError("motion-profile content ID is invalid")
    return {
        "schema": MOTION_PROFILE_SCHEMA,
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "report_id": report_id,
        "input": {"path": str(source), "sha256": reference["sha256"].lower()},
        "planner_limits": dict(reproduced["planner_limits"]),
    }
