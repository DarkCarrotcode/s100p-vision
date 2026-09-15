from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .deployment_evidence import canonical_sha256, is_sha256, sha256_file
from .energy_calibration import integrate_energy_wh
from .mcu import validate_ack_log


EXECUTION_RECEIPT_SCHEMA = "sanitation-supervised-trial-execution/1"
EXECUTION_LIMITS = {
    "minimum_odometry_samples": 10,
    "maximum_odometry_gap_s": 0.20,
    "maximum_bms_gap_s": 1.0,
    "maximum_distance_relative_error": 0.05,
    "maximum_distance_absolute_error_m": 0.20,
}


def _samples(payload: Any, *, label: str, minimum: int) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(payload, dict):
        raise ValueError(f"{label} payload must be an object")
    clock_id = payload.get("clock_id")
    rows = payload.get("samples")
    if not isinstance(clock_id, str) or not clock_id.strip():
        raise ValueError(f"{label} requires clock_id")
    if not isinstance(rows, list) or len(rows) < minimum:
        raise ValueError(f"{label} requires at least {minimum} samples")
    timestamps = [float(row["timestamp_s"]) for row in rows]
    if any(not math.isfinite(value) for value in timestamps) or any(
        right <= left for left, right in zip(timestamps, timestamps[1:])
    ):
        raise ValueError(f"{label} timestamps must be finite and strictly increasing")
    return clock_id, rows


def _route_polyline(plan: dict[str, Any]) -> np.ndarray:
    start = plan.get("start")
    if not isinstance(start, dict):
        raise ValueError("plan lacks a start pose")
    points = [(float(start["x_m"]), float(start["y_m"]))]
    legs = plan.get("legs")
    if not isinstance(legs, list) or not legs:
        raise ValueError("execution receipt requires a non-empty planned route")
    for leg in legs:
        waypoints = leg.get("waypoints_xy_m") if isinstance(leg, dict) else None
        if not isinstance(waypoints, list) or len(waypoints) < 2:
            raise ValueError("plan leg lacks route waypoints")
        for raw in waypoints:
            point = (float(raw[0]), float(raw[1]))
            if not all(math.isfinite(value) for value in point):
                raise ValueError("plan route contains non-finite waypoints")
            if point != points[-1]:
                points.append(point)
    if len(points) < 2:
        raise ValueError("planned route has no displacement")
    return np.asarray(points, dtype=np.float64)


def _point_to_polyline_distances(points: np.ndarray, route: np.ndarray) -> np.ndarray:
    starts = route[:-1]
    vectors = route[1:] - starts
    denominators = np.sum(vectors * vectors, axis=1)
    result = np.empty(len(points), dtype=np.float64)
    for index, point in enumerate(points):
        offsets = point - starts
        fractions = np.divide(
            np.sum(offsets * vectors, axis=1),
            denominators,
            out=np.zeros_like(denominators),
            where=denominators > 0.0,
        )
        fractions = np.clip(fractions, 0.0, 1.0)
        projections = starts + fractions[:, None] * vectors
        result[index] = float(np.min(np.linalg.norm(projections - point, axis=1)))
    return result


def analyze_supervised_trial_execution(
    plan: dict[str, Any],
    ack_payload: bytes,
    odometry_payload: Any,
    bms_payload: Any,
    *,
    minimum_odometry_samples: int = 10,
    maximum_odometry_gap_s: float = 0.20,
    maximum_bms_gap_s: float = 1.0,
    maximum_distance_relative_error: float = 0.05,
    maximum_distance_absolute_error_m: float = 0.20,
) -> dict[str, Any]:
    if minimum_odometry_samples < 3:
        raise ValueError("minimum_odometry_samples must be at least 3")
    for name, value in (
        ("maximum_odometry_gap_s", maximum_odometry_gap_s),
        ("maximum_bms_gap_s", maximum_bms_gap_s),
        ("maximum_distance_relative_error", maximum_distance_relative_error),
        ("maximum_distance_absolute_error_m", maximum_distance_absolute_error_m),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    clock, odometry = _samples(
        odometry_payload, label="odometry", minimum=minimum_odometry_samples
    )
    bms_clock, bms = _samples(bms_payload, label="BMS", minimum=2)
    if clock != bms_clock:
        raise ValueError("odometry and BMS must use the same monotonic clock_id")
    odometry_t = np.asarray([float(row["timestamp_s"]) for row in odometry])
    bms_t = np.asarray([float(row["timestamp_s"]) for row in bms])
    odometry_gap = float(np.max(np.diff(odometry_t)))
    bms_gap = float(np.max(np.diff(bms_t)))
    positions = np.asarray(
        [[float(row["x_m"]), float(row["y_m"])] for row in odometry],
        dtype=np.float64,
    )
    if not np.isfinite(positions).all():
        raise ValueError("odometry positions must be finite")
    route = _route_polyline(plan)
    actual_distance = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    command_distance = sum(
        float(command.get("distance_m", 0.0))
        for command in plan.get("commands", [])
        if command.get("action") == "drive"
    )
    if not math.isfinite(command_distance) or command_distance <= 0.0:
        raise ValueError("plan has no positive commanded drive distance")
    allowed_distance_error = max(
        maximum_distance_absolute_error_m,
        command_distance * maximum_distance_relative_error,
    )
    distance_error = abs(actual_distance - command_distance)
    cross_track = _point_to_polyline_distances(positions, route)
    p95_cross_track = float(np.percentile(cross_track, 95))
    maximum_cross_track = float(np.max(cross_track))
    start_error = float(np.linalg.norm(positions[0] - route[0]))
    end_error = float(np.linalg.norm(positions[-1] - route[-1]))
    envelope = plan.get("safety_envelope")
    if not isinstance(envelope, dict):
        raise ValueError("plan lacks a safety envelope")
    tracking_budget = float(envelope.get("control_tracking_error_m", 0.0))
    localization_budget = float(envelope.get("vehicle_localization_error_m", 0.0))
    if (
        not math.isfinite(tracking_budget)
        or not math.isfinite(localization_budget)
        or tracking_budget <= 0.0
        or localization_budget < 0.0
    ):
        raise ValueError("plan lacks positive target-vehicle tracking-error budget")
    p95_budget = tracking_budget + localization_budget
    acknowledgements, authorized_targets = validate_ack_log(plan, ack_payload)
    hardware_commands = [
        row for row in plan.get("commands", [])
        if row.get("action") != "target_reached"
    ]
    expected_targets = [
        int(row["target_id"]) for row in plan.get("commands", [])
        if row.get("action") == "target_reached" and row.get("commit_eligible") is True
    ]
    all_acknowledged = len(acknowledgements) == len(hardware_commands)
    final_stop = bool(
        hardware_commands
        and hardware_commands[-1].get("action") == "stop"
        and all_acknowledged
        and acknowledgements[-1].action == "stop"
    )
    target_set_complete = set(authorized_targets) == set(expected_targets)
    bms_covers_execution = bool(
        bms_t[0] <= odometry_t[0] and bms_t[-1] >= odometry_t[-1]
    )
    energy_wh = integrate_energy_wh(bms)
    checks = {
        "complete_hardware_ack_stream": all_acknowledged,
        "final_stop_acknowledged": final_stop,
        "all_cleaning_targets_acknowledged": target_set_complete,
        "shared_monotonic_clock": clock == bms_clock,
        "bms_covers_execution_interval": bms_covers_execution,
        "odometry_gap": odometry_gap <= maximum_odometry_gap_s + 1e-9,
        "bms_gap": bms_gap <= maximum_bms_gap_s + 1e-9,
        "odometry_distance_matches_commands": distance_error <= allowed_distance_error,
        "start_pose_within_budget": start_error <= p95_budget,
        "end_pose_within_budget": end_error <= p95_budget,
        "p95_cross_track_within_budget": p95_cross_track <= p95_budget,
        "positive_measured_energy": math.isfinite(energy_wh) and energy_wh > 0.0,
    }
    return {
        "execution": {
            "clock_id": clock,
            "start_timestamp_s": float(odometry_t[0]),
            "end_timestamp_s": float(odometry_t[-1]),
            "duration_s": float(odometry_t[-1] - odometry_t[0]),
            "odometry_samples": len(odometry),
            "odometry_maximum_gap_s": odometry_gap,
            "bms_samples": len(bms),
            "bms_maximum_gap_s": bms_gap,
            "energy_wh": energy_wh,
            "acknowledgements": len(acknowledgements),
            "hardware_commands": len(hardware_commands),
            "authorized_target_ids": authorized_targets,
        },
        "trajectory": {
            "commanded_distance_m": command_distance,
            "actual_odometry_distance_m": actual_distance,
            "absolute_distance_error_m": distance_error,
            "allowed_distance_error_m": allowed_distance_error,
            "start_error_m": start_error,
            "end_error_m": end_error,
            "p95_cross_track_error_m": p95_cross_track,
            "maximum_cross_track_error_m": maximum_cross_track,
            "tracking_plus_localization_budget_m": p95_budget,
        },
        "gates": {
            "minimum_odometry_samples": minimum_odometry_samples,
            "maximum_odometry_gap_s": maximum_odometry_gap_s,
            "maximum_bms_gap_s": maximum_bms_gap_s,
            "maximum_distance_relative_error": maximum_distance_relative_error,
            "maximum_distance_absolute_error_m": maximum_distance_absolute_error_m,
        },
        "checks": checks,
        "qualified": all(checks.values()),
    }


def validate_execution_receipt(
    reference: Any,
    *,
    expected_trial_id: str,
    sequence_run_report_sha256: str,
    bms_log_sha256: str,
    verify_files: bool = True,
) -> dict[str, Any]:
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError("execution receipt reference is missing")
    path = Path(reference["path"]).resolve()
    if not is_sha256(reference.get("sha256")) or (
        verify_files and (not path.is_file() or sha256_file(path) != reference["sha256"])
    ):
        raise ValueError("execution receipt is missing or changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == EXECUTION_RECEIPT_SCHEMA
        and payload.get("evidence_scope") == "supervised_trial"
        and payload.get("trial_id") == expected_trial_id
        and payload.get("qualified") is True
    ):
        raise ValueError("execution receipt is invalid or unqualified")
    checks = payload.get("checks")
    if not isinstance(checks, dict) or not checks or any(value is not True for value in checks.values()):
        raise ValueError("execution receipt contains failed checks")
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("execution receipt input provenance is missing")
    run = inputs.get("sequence_run_report")
    bms = inputs.get("bms_log")
    if not isinstance(run, dict) or run.get("sha256") != sequence_run_report_sha256:
        raise ValueError("execution receipt uses a different sequence run")
    if not isinstance(bms, dict) or bms.get("sha256") != bms_log_sha256:
        raise ValueError("execution receipt uses a different BMS log")
    for name in ("sequence_run_report", "plan", "ack_log", "odometry", "bms_log"):
        row = inputs.get(name)
        if not isinstance(row, dict) or not isinstance(row.get("path"), str) or not is_sha256(row.get("sha256")):
            raise ValueError(f"execution receipt {name} provenance is invalid")
        source = Path(row["path"]).resolve()
        if verify_files and (not source.is_file() or sha256_file(source) != row["sha256"]):
            raise ValueError(f"execution receipt {name} source is missing or changed")
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("execution receipt gates are missing")
    for name, required in EXECUTION_LIMITS.items():
        value = gates.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"execution receipt gate is invalid: {name}")
        if name == "minimum_odometry_samples":
            if int(value) < required:
                raise ValueError("execution receipt weakens odometry sample minimum")
        elif float(value) > required:
            raise ValueError(f"execution receipt weakens maximum gate: {name}")
    reproduced = analyze_supervised_trial_execution(
        json.loads(Path(inputs["plan"]["path"]).read_text(encoding="utf-8")),
        Path(inputs["ack_log"]["path"]).read_bytes(),
        json.loads(Path(inputs["odometry"]["path"]).read_text(encoding="utf-8")),
        json.loads(Path(inputs["bms_log"]["path"]).read_text(encoding="utf-8")),
        minimum_odometry_samples=int(gates["minimum_odometry_samples"]),
        maximum_odometry_gap_s=float(gates["maximum_odometry_gap_s"]),
        maximum_bms_gap_s=float(gates["maximum_bms_gap_s"]),
        maximum_distance_relative_error=float(gates["maximum_distance_relative_error"]),
        maximum_distance_absolute_error_m=float(gates["maximum_distance_absolute_error_m"]),
    )
    for name in ("execution", "trajectory", "gates", "checks", "qualified"):
        if reproduced[name] != payload.get(name):
            raise ValueError(f"execution receipt {name} differs from reproduced evidence")
    receipt_id = payload.get("receipt_id")
    if not is_sha256(receipt_id) or receipt_id != canonical_sha256({
        key: value for key, value in payload.items() if key != "receipt_id"
    }):
        raise ValueError("execution receipt content ID is invalid")
    return {
        "path": str(path),
        "sha256": reference["sha256"],
        "receipt_id": receipt_id,
        "trial_id": expected_trial_id,
        "energy_wh": float(payload["execution"]["energy_wh"]),
        "execution": payload["execution"],
        "trajectory": payload["trajectory"],
        "inputs": inputs,
    }
