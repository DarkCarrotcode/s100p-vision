from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .deployment_evidence import canonical_sha256, is_sha256, sha256_file
from .energy_calibration import COEFFICIENT_NAMES, integrate_energy_wh
from .trial_execution import validate_execution_receipt
from .cleaning_outcome import validate_cleaning_outcome


ENERGY_CALIBRATION_SCHEMA = "sanitation-energy-calibration/2"
ROUTE_ENERGY_ACCEPTANCE_SCHEMA = "sanitation-paired-route-trials/2"
PLANNER_IDENTITY_SCHEMA = "sanitation-planner-identity/1"

ENERGY_CALIBRATION_LIMITS = {
    "minimum_calibration_trials": 8,
    "minimum_validation_trials": 4,
    "maximum_validation_mape": 0.15,
    "minimum_validation_r2": 0.80,
    "maximum_design_condition": 20.0,
    "minimum_calibration_sessions": 2,
    "minimum_validation_sessions": 1,
    "minimum_calibration_capture_groups": 4,
    "minimum_validation_capture_groups": 2,
}

ROUTE_ENERGY_LIMITS = {
    "minimum_pairs": 10,
    "minimum_energy_reduction": 0.05,
    "maximum_time_increase": 0.0,
    "minimum_litter_coverage": 0.95,
    "maximum_coverage_drop": 0.01,
    "minimum_order_fraction": 0.40,
    "minimum_sessions": 3,
    "minimum_routes": 3,
    "minimum_capture_groups": 5,
    "minimum_cleaning_materials": 3,
    "minimum_cleaning_surface_conditions": 2,
    "minimum_bootstrap_repetitions": 10000,
}


def _finite_number(value: Any, *, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{name} is invalid")
    return result


def _validate_report_identity(payload: dict[str, Any], field: str) -> None:
    identity = payload.get(field)
    if not is_sha256(identity):
        raise ValueError(f"{field} is missing or invalid")
    expected = canonical_sha256({key: value for key, value in payload.items() if key != field})
    if identity != expected:
        raise ValueError(f"{field} does not match report contents")


def _verify_bound_file(reference: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise ValueError(f"{label} provenance is missing")
    path_value = reference.get("path")
    digest = reference.get("sha256")
    if not isinstance(path_value, str) or not is_sha256(digest):
        raise ValueError(f"{label} provenance is invalid")
    path = Path(path_value).resolve()
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"{label} source is missing or changed")
    return {**reference, "path": str(path), "sha256": digest.lower()}


def build_planner_identity(config: Any) -> dict[str, Any]:
    implementation = Path(__file__).with_name("planning.py").resolve()
    payload = {
        "schema": PLANNER_IDENTITY_SCHEMA,
        "implementation": {
            "path": str(implementation),
            "sha256": sha256_file(implementation),
        },
        "planner_config": asdict(config),
    }
    return {**payload, "planner_id": canonical_sha256(payload)}


def validate_planner_identity(payload: Any, *, verify_implementation: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != PLANNER_IDENTITY_SCHEMA:
        raise ValueError("planner identity has an unsupported schema")
    implementation = payload.get("implementation")
    parameters = payload.get("planner_config")
    if not isinstance(implementation, dict) or not isinstance(parameters, dict):
        raise ValueError("planner identity is incomplete")
    if verify_implementation:
        normalized = _verify_bound_file(implementation, label="planner implementation")
    elif not is_sha256(implementation.get("sha256")):
        raise ValueError("planner implementation SHA-256 is invalid")
    else:
        normalized = implementation
    expected = canonical_sha256({
        "schema": payload["schema"],
        "implementation": implementation,
        "planner_config": parameters,
    })
    if payload.get("planner_id") != expected:
        raise ValueError("planner identity content ID is invalid")
    return {**payload, "implementation": normalized}


def validate_supervised_trial_run_report(
    reference: Any,
    *,
    expected_trial_id: str,
    energy_calibration_sha256: str,
    board_acceptance_sha256: str,
    verify_files: bool = True,
) -> dict[str, Any]:
    normalized_reference = (
        _verify_bound_file(reference, label="supervised sequence run report")
        if verify_files else reference
    )
    if not isinstance(normalized_reference, dict) or not isinstance(normalized_reference.get("path"), str):
        raise ValueError("supervised sequence run report reference is invalid")
    path = Path(normalized_reference["path"]).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    trial = payload.get("supervised_trial") if isinstance(payload, dict) else None
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == "sanitation-recorded-route-run/1"
        and payload.get("evidence_scope") == "supervised_trial"
        and payload.get("supervised_trial_motion_authorized") is True
        and payload.get("target_vehicle_motion_authorized") is False
        and isinstance(trial, dict)
        and trial.get("trial_id") == expected_trial_id
        and trial.get("production_energy_claim_authorized") is False
    ):
        raise ValueError("invalid or unauthorized supervised sequence run report")
    checks = payload.get("checks")
    required_checks = {
        "latest_pose_and_ground_plane_valid",
        "all_pose_and_ground_plane_evidence_valid",
        "safety_envelope_qualified",
        "motion_profile_qualified",
        "all_traversable_surface_masks_valid",
        "traversable_surface_evidence_qualified",
        "perception_frozen_test_qualified",
        "s100p_qwen_board_acceptance_qualified",
        "energy_calibration_qualified",
        "all_planned_targets_reachable",
    }
    if not isinstance(checks, dict) or any(checks.get(name) is not True for name in required_checks):
        raise ValueError("supervised sequence run lacks qualified perception/mapping/motion checks")
    if checks.get("paired_route_energy_acceptance_qualified") is not False:
        raise ValueError("supervised sequence run improperly claims production energy acceptance")
    energy = payload.get("energy_calibration")
    board = payload.get("board_acceptance")
    if not isinstance(energy, dict) or energy.get("sha256") != energy_calibration_sha256:
        raise ValueError("supervised sequence run uses a different energy calibration")
    if not isinstance(board, dict) or board.get("sha256") != board_acceptance_sha256:
        raise ValueError("supervised sequence run uses a different board acceptance")
    planner = validate_planner_identity(
        payload.get("planner_identity"), verify_implementation=verify_files
    )
    if trial.get("planner_id") != planner["planner_id"]:
        raise ValueError("supervised trial planner identity is inconsistent")
    artifacts = payload.get("artifacts")
    plan = artifacts.get("plan") if isinstance(artifacts, dict) else None
    mcu = artifacts.get("mcu") if isinstance(artifacts, dict) else None
    if verify_files:
        plan = _verify_bound_file(plan, label="supervised trial plan")
        if not isinstance(mcu, dict):
            raise ValueError("supervised trial MCU artifact is missing")
        binary = _verify_bound_file(
            {"path": mcu.get("binary_file"), "sha256": mcu.get("binary_sha256")},
            label="supervised trial MCU binary",
        )
    else:
        binary = {
            "path": mcu.get("binary_file") if isinstance(mcu, dict) else None,
            "sha256": mcu.get("binary_sha256") if isinstance(mcu, dict) else None,
        }
    content_id = payload.get("run_content_id")
    if not is_sha256(content_id) or content_id != canonical_sha256({
        key: value for key, value in payload.items() if key != "run_content_id"
    }):
        raise ValueError("supervised sequence run content ID is invalid")
    return {
        "path": str(path),
        "sha256": normalized_reference.get("sha256"),
        "run_content_id": content_id,
        "trial_id": expected_trial_id,
        "planner_identity": planner,
        "plan": plan,
        "mcu_binary": binary,
    }


def validate_target_energy_calibration(
    payload: Any,
    *,
    report_path: Path,
    verify_sources: bool = True,
) -> dict[str, Any]:
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == ENERGY_CALIBRATION_SCHEMA
        and payload.get("profile") == "acceptance"
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("qualified") is True
        and payload.get("qualified_for_target_vehicle") is True
    ):
        raise ValueError("target vehicle requires a qualified energy calibration /2 report")
    checks = payload.get("checks")
    if not isinstance(checks, dict) or not checks or any(value is not True for value in checks.values()):
        raise ValueError("energy calibration contains failed or invalid checks")
    required_checks = {
        "calibration_trial_count", "identifiable_rank", "design_condition",
        "coefficients_nonnegative", "validation_trial_count", "validation_mape",
        "validation_r2", "target_vehicle_evidence", "calibration_session_count",
        "validation_session_count", "calibration_capture_group_count",
        "validation_capture_group_count", "independent_validation_sessions",
        "independent_validation_capture_groups",
        "raw_bms_logs_verified",
        "coefficients_strictly_positive",
    }
    if not required_checks.issubset(checks):
        raise ValueError("energy calibration lacks strict target-vehicle checks")
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("energy calibration gates are missing")
    for name, required in ENERGY_CALIBRATION_LIMITS.items():
        value = _finite_number(gates.get(name), name=f"energy calibration gate {name}", minimum=0.0)
        if name.startswith("maximum_"):
            if value > required:
                raise ValueError(f"energy calibration weakens maximum gate: {name}")
        elif value < required:
            raise ValueError(f"energy calibration weakens minimum gate: {name}")
    calibration = payload.get("calibration")
    validation = payload.get("validation")
    if not isinstance(calibration, dict) or not isinstance(validation, dict):
        raise ValueError("energy calibration metrics are missing")
    if int(calibration.get("trials", 0)) < ENERGY_CALIBRATION_LIMITS["minimum_calibration_trials"]:
        raise ValueError("too few energy calibration trials")
    if int(calibration.get("normalized_design_rank", 0)) != len(COEFFICIENT_NAMES):
        raise ValueError("energy calibration design is not identifiable")
    if _finite_number(
        calibration.get("normalized_design_condition"), name="energy design condition", minimum=0.0
    ) > ENERGY_CALIBRATION_LIMITS["maximum_design_condition"]:
        raise ValueError("energy calibration design is ill-conditioned")
    metrics = validation.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("energy validation metrics are missing")
    if int(validation.get("trials", 0)) < ENERGY_CALIBRATION_LIMITS["minimum_validation_trials"]:
        raise ValueError("too few independent energy validation trials")
    if _finite_number(metrics.get("mape"), name="energy validation MAPE", minimum=0.0) > (
        ENERGY_CALIBRATION_LIMITS["maximum_validation_mape"]
    ):
        raise ValueError("energy validation MAPE exceeds the production limit")
    if _finite_number(metrics.get("r2"), name="energy validation R2") < (
        ENERGY_CALIBRATION_LIMITS["minimum_validation_r2"]
    ):
        raise ValueError("energy validation R2 is below the production limit")
    coefficients = payload.get("coefficients")
    planner = payload.get("planner_config")
    if not isinstance(coefficients, dict) or set(coefficients) != set(COEFFICIENT_NAMES):
        raise ValueError("energy calibration coefficients are incomplete")
    normalized_coefficients = {
        name: _finite_number(coefficients[name], name=f"energy coefficient {name}", minimum=0.0)
        for name in COEFFICIENT_NAMES
    }
    if any(value <= 0.0 for value in normalized_coefficients.values()):
        raise ValueError("target planner energy coefficients must be strictly positive")
    if planner != coefficients:
        raise ValueError("planner energy coefficients differ from calibration")
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("energy calibration input provenance is missing")
    normalized_inputs: dict[str, Any] = {}
    for split in ("calibration", "validation"):
        reference = inputs.get(split)
        if verify_sources:
            normalized_inputs[split] = _verify_bound_file(reference, label=f"energy {split}")
        elif not isinstance(reference, dict) or not is_sha256(reference.get("sha256")):
            raise ValueError(f"energy {split} provenance is invalid")
        else:
            normalized_inputs[split] = reference
    source_payloads = {
        split: json.loads(Path(normalized_inputs[split]["path"]).read_text(encoding="utf-8"))
        for split in ("calibration", "validation")
    }
    source_rows: dict[str, list[dict[str, Any]]] = {}
    for split, source_payload in source_payloads.items():
        if not isinstance(source_payload, dict) or source_payload.get("evidence_scope") != "target_vehicle":
            raise ValueError(f"energy {split} source is not target-vehicle evidence")
        rows = source_payload.get("trials")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"energy {split} trial source is invalid")
        source_rows[split] = rows
    if source_payloads["calibration"].get("dataset_fingerprint_sha256") != (
        source_payloads["validation"].get("dataset_fingerprint_sha256")
    ) or not is_sha256(source_payloads["calibration"].get("dataset_fingerprint_sha256")):
        raise ValueError("energy calibration and validation fingerprints differ")
    calibration_sessions = {str(row.get("session_id", "")) for row in source_rows["calibration"]}
    validation_sessions = {str(row.get("session_id", "")) for row in source_rows["validation"]}
    calibration_groups = {str(row.get("capture_group_id", "")) for row in source_rows["calibration"]}
    validation_groups = {str(row.get("capture_group_id", "")) for row in source_rows["validation"]}
    if "" in calibration_sessions | validation_sessions | calibration_groups | validation_groups:
        raise ValueError("energy trial capture provenance is incomplete")
    if calibration_sessions & validation_sessions or calibration_groups & validation_groups:
        raise ValueError("energy validation source is not independent")
    support = payload.get("support")
    if not isinstance(support, dict):
        raise ValueError("energy calibration support is missing")
    for split, session_floor, group_floor in (
        ("calibration", ENERGY_CALIBRATION_LIMITS["minimum_calibration_sessions"], ENERGY_CALIBRATION_LIMITS["minimum_calibration_capture_groups"]),
        ("validation", ENERGY_CALIBRATION_LIMITS["minimum_validation_sessions"], ENERGY_CALIBRATION_LIMITS["minimum_validation_capture_groups"]),
    ):
        row = support.get(split)
        if not isinstance(row, dict) or int(row.get("sessions", 0)) < session_floor or int(row.get("capture_groups", 0)) < group_floor:
            raise ValueError(f"energy {split} support is insufficient")
        expected = {
            "trials": len(source_rows[split]),
            "sessions": len(calibration_sessions if split == "calibration" else validation_sessions),
            "capture_groups": len(calibration_groups if split == "calibration" else validation_groups),
        }
        if row != expected:
            raise ValueError(f"energy {split} support differs from source")
    raw_logs = payload.get("raw_bms_logs")
    if not isinstance(raw_logs, list) or len(raw_logs) < (
        ENERGY_CALIBRATION_LIMITS["minimum_calibration_trials"] + ENERGY_CALIBRATION_LIMITS["minimum_validation_trials"]
    ):
        raise ValueError("energy calibration lacks bound raw BMS logs")
    normalized_logs = [
        _verify_bound_file(row, label="energy raw BMS log") if verify_sources else row
        for row in raw_logs
    ]
    source_log_identities = [
        (str(Path(row["bms_log"]["path"]).resolve()), str(row["bms_log"]["sha256"]))
        for split in ("calibration", "validation")
        for row in source_rows[split]
        if isinstance(row.get("bms_log"), dict)
    ]
    report_log_identities = [(row["path"], row["sha256"]) for row in normalized_logs]
    if source_log_identities != report_log_identities:
        raise ValueError("energy raw BMS logs differ from trial source")
    from .energy_calibration import fit_energy_model, parse_trial
    reproduced_trials: dict[str, list[Any]] = {}
    for split in ("calibration", "validation"):
        reproduced_trials[split] = []
        for row in source_rows[split]:
            log_path = Path(str(row["bms_log"]["path"])).resolve()
            raw = json.loads(log_path.read_text(encoding="utf-8"))
            samples = raw.get("samples") if isinstance(raw, dict) else raw
            if not isinstance(samples, list) or len(samples) < 2:
                raise ValueError("energy raw BMS log has too few samples")
            normalized = {**row, "samples": samples}
            normalized.pop("energy_wh", None)
            reproduced_trials[split].append(parse_trial(normalized))
    reproduced = fit_energy_model(
        reproduced_trials["calibration"],
        reproduced_trials["validation"],
        minimum_calibration_trials=int(gates["minimum_calibration_trials"]),
        minimum_validation_trials=int(gates["minimum_validation_trials"]),
        maximum_validation_mape=float(gates["maximum_validation_mape"]),
        minimum_validation_r2=float(gates["minimum_validation_r2"]),
        maximum_design_condition=float(gates["maximum_design_condition"]),
    )
    for field in ("coefficients", "calibration", "validation"):
        if reproduced[field] != payload.get(field):
            raise ValueError(f"energy calibration {field} differs from reproduced analysis")
    _validate_report_identity(payload, "calibration_id")
    return {
        "path": str(report_path.resolve()),
        "sha256": sha256_file(report_path.resolve()),
        "schema": payload["schema"],
        "calibration_id": payload["calibration_id"],
        "evidence_scope": payload["evidence_scope"],
        "qualified": True,
        "coefficients": normalized_coefficients,
        "gates": gates,
        "support": support,
        "inputs": normalized_inputs,
        "raw_bms_logs": normalized_logs,
    }


def validate_target_route_energy_acceptance(
    payload: Any,
    *,
    report_path: Path,
    energy_calibration_sha256: str,
    board_acceptance_sha256: str,
    planner_identity: dict[str, Any] | None = None,
    verify_sources: bool = True,
) -> dict[str, Any]:
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == ROUTE_ENERGY_ACCEPTANCE_SCHEMA
        and payload.get("profile") == "acceptance"
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("qualified") is True
        and payload.get("qualified_for_target_vehicle") is True
    ):
        raise ValueError("target vehicle requires a qualified paired-route energy /2 report")
    checks = payload.get("checks")
    required_checks = {
        "minimum_pairs", "balanced_execution_order", "all_runs_safety_passed",
        "all_runs_minimum_coverage", "coverage_not_degraded", "mean_energy_reduction",
        "energy_reduction_ci_lower", "mean_time_increase", "target_vehicle_evidence",
        "minimum_sessions", "minimum_routes", "minimum_capture_groups",
        "minimum_cleaning_materials", "minimum_cleaning_surface_conditions",
        "source_bound_to_energy_calibration", "source_bound_to_board_acceptance",
        "all_candidate_runs_bound_to_calibration", "all_runs_bound_to_deployment",
        "raw_bms_logs_verified", "raw_safety_logs_verified",
        "candidate_planner_identity_consistent",
        "supervised_sequence_runs_verified",
        "completed_execution_receipts_verified",
        "independent_cleaning_outcomes_verified",
    }
    if not isinstance(checks, dict) or not required_checks.issubset(checks) or any(
        value is not True for value in checks.values()
    ):
        raise ValueError("paired-route energy acceptance contains failed or missing checks")
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("paired-route energy gates are missing")
    for name, required in ROUTE_ENERGY_LIMITS.items():
        value = _finite_number(
            gates.get(name), name=f"paired-route gate {name}",
            minimum=None if name == "maximum_time_increase" else 0.0,
        )
        if name in {"maximum_time_increase", "maximum_coverage_drop"}:
            if value > required:
                raise ValueError(f"paired-route acceptance weakens maximum gate: {name}")
        elif value < required:
            raise ValueError(f"paired-route acceptance weakens minimum gate: {name}")
    if int(payload.get("pairs", 0)) < ROUTE_ENERGY_LIMITS["minimum_pairs"]:
        raise ValueError("too few paired route trials")
    support = payload.get("support")
    if not isinstance(support, dict) or any(
        int(support.get(name, 0)) < ROUTE_ENERGY_LIMITS[f"minimum_{name}"]
        for name in (
            "sessions", "routes", "capture_groups", "cleaning_materials",
            "cleaning_surface_conditions",
        )
    ):
        raise ValueError("paired-route support is insufficient")
    reduction = payload.get("energy_reduction")
    if not isinstance(reduction, dict):
        raise ValueError("paired-route energy reduction metrics are missing")
    interval = reduction.get("bootstrap_95_percent_ci_mean")
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("paired-route energy confidence interval is invalid")
    if _finite_number(reduction.get("mean"), name="mean energy reduction") < (
        ROUTE_ENERGY_LIMITS["minimum_energy_reduction"]
    ) or _finite_number(interval[0], name="energy reduction CI lower") < (
        ROUTE_ENERGY_LIMITS["minimum_energy_reduction"]
    ):
        raise ValueError("paired-route energy saving is not statistically supported")
    links = payload.get("bound_evidence")
    if not isinstance(links, dict):
        raise ValueError("paired-route bound evidence is missing")
    calibration = links.get("energy_calibration")
    board = links.get("board_acceptance")
    if not isinstance(calibration, dict) or calibration.get("sha256") != energy_calibration_sha256:
        raise ValueError("paired-route evidence uses a different energy calibration")
    if not isinstance(board, dict) or board.get("sha256") != board_acceptance_sha256:
        raise ValueError("paired-route evidence uses a different board acceptance")
    if verify_sources:
        calibration = _verify_bound_file(calibration, label="bound energy calibration")
        board = _verify_bound_file(board, label="bound board acceptance")
        source = _verify_bound_file(payload.get("input"), label="paired route trial")
    else:
        source = payload.get("input")
    source_payload = json.loads(Path(str(source["path"])).read_text(encoding="utf-8"))
    source_pairs = source_payload.get("pairs") if isinstance(source_payload, dict) else None
    if source_payload.get("evidence_scope") != "target_vehicle" or not isinstance(source_pairs, list):
        raise ValueError("paired-route source is not target-vehicle evidence")
    expected_support = {
        "sessions": len({str(row.get("session_id", "")) for row in source_pairs}),
        "routes": len({str(row.get("route_id", "")) for row in source_pairs}),
        "capture_groups": len({str(row.get("capture_group_id", "")) for row in source_pairs}),
    }
    if "" in {
        str(row.get(name, ""))
        for row in source_pairs
        for name in ("session_id", "route_id", "capture_group_id")
    } or any(support.get(name) != value for name, value in expected_support.items()) or int(payload["pairs"]) != len(source_pairs):
        raise ValueError("paired-route support differs from source")
    calibration_payload = json.loads(Path(str(calibration["path"])).read_text(encoding="utf-8"))
    board_payload = json.loads(Path(str(board["path"])).read_text(encoding="utf-8"))
    deployment = board_payload.get("deployment_manifest")
    if not isinstance(deployment, dict) or not is_sha256(deployment.get("sha256")):
        raise ValueError("paired-route board source lacks deployment provenance")
    normalized_pairs = []
    accepted_planner = validate_planner_identity(
        payload.get("planner_identity"), verify_implementation=verify_sources
    )
    if planner_identity is not None and accepted_planner.get("planner_id") != planner_identity.get("planner_id"):
        raise ValueError("paired-route acceptance was produced by a different planner")
    source_raw: dict[str, list[tuple[str, str]]] = {
        "bms": [], "safety": [], "sequence_runs": [], "execution_receipts": [],
        "cleaning_outcomes": [],
    }
    observed_cleaning_materials: set[str] = set()
    observed_cleaning_surface_conditions: set[str] = set()
    for pair in source_pairs:
        normalized_pair = {**pair}
        layout_id = pair.get("layout_id")
        if not isinstance(layout_id, str) or not layout_id.strip():
            raise ValueError("paired-route source lacks a shared layout_id")
        pair_camera_pose_id = None
        for side in ("baseline", "candidate"):
            run = pair.get(side)
            if not isinstance(run, dict) or run.get("deployment_manifest_sha256") != deployment["sha256"]:
                raise ValueError("paired-route run differs from accepted deployment")
            trial_id = run.get("supervised_trial_id")
            if not isinstance(trial_id, str) or not trial_id:
                raise ValueError("paired-route source lacks supervised trial identity")
            run_evidence = validate_supervised_trial_run_report(
                run.get("sequence_run_report"),
                expected_trial_id=trial_id,
                energy_calibration_sha256=energy_calibration_sha256,
                board_acceptance_sha256=board_acceptance_sha256,
                verify_files=verify_sources,
            )
            source_raw["sequence_runs"].append(
                (run_evidence["path"], str(run_evidence["sha256"]))
            )
            normalized_run = {**run}
            for field, kind in (("bms_log", "bms"), ("safety_log", "safety")):
                reference = run.get(field)
                if not isinstance(reference, dict) or not is_sha256(reference.get("sha256")):
                    raise ValueError(f"paired-route source lacks {field}")
                log_path = Path(str(reference.get("path", ""))).resolve()
                source_raw[kind].append((str(log_path), reference["sha256"]))
            bms_payload = json.loads(Path(source_raw["bms"][-1][0]).read_text(encoding="utf-8"))
            samples = bms_payload.get("samples") if isinstance(bms_payload, dict) else bms_payload
            safety_payload = json.loads(Path(source_raw["safety"][-1][0]).read_text(encoding="utf-8"))
            safety_qualification = safety_payload.get("safety_qualification") if isinstance(safety_payload, dict) else None
            speed_transition = safety_payload.get("speed_transition") if isinstance(safety_payload, dict) else None
            if not (
                isinstance(samples, list)
                and len(samples) >= 2
                and isinstance(safety_payload, dict)
                and safety_payload.get("schema") == "sanitation-plan-acceptance/3"
                and safety_payload.get("passed") is True
                and isinstance(safety_qualification, dict)
                and safety_qualification.get("required_for_this_run") is True
                and safety_qualification.get("required_envelope_qualified_for_target_vehicle") is True
                and safety_qualification.get("plan_envelope_qualified_for_target_vehicle") is True
                and isinstance(speed_transition, dict)
                and speed_transition.get("qualified_for_target_vehicle") is True
            ):
                raise ValueError("paired-route raw logs do not contain valid BMS/safety evidence")
            normalized_run["samples"] = samples
            normalized_run["safety_passed"] = True
            normalized_run.pop("energy_wh", None)
            normalized_pair[side] = normalized_run
            receipt = validate_execution_receipt(
                run.get("execution_receipt"),
                expected_trial_id=trial_id,
                sequence_run_report_sha256=run_evidence["sha256"],
                bms_log_sha256=source_raw["bms"][-1][1],
                verify_files=verify_sources,
            )
            if not math.isclose(
                receipt["energy_wh"], integrate_energy_wh(samples),
                rel_tol=1e-9, abs_tol=1e-9,
            ):
                raise ValueError("paired-route execution receipt energy differs from BMS")
            source_raw["execution_receipts"].append(
                (receipt["path"], receipt["sha256"])
            )
            outcome = validate_cleaning_outcome(
                run.get("cleaning_outcome"),
                expected_trial_id=trial_id,
                expected_layout_id=layout_id,
                verify_files=verify_sources,
            )
            source_raw["cleaning_outcomes"].append(
                (outcome["path"], outcome["sha256"])
            )
            observed_cleaning_materials.update(outcome["materials"])
            observed_cleaning_surface_conditions.add(outcome["surface_condition"])
            if pair_camera_pose_id is None:
                pair_camera_pose_id = outcome["camera_pose_id"]
            elif outcome["camera_pose_id"] != pair_camera_pose_id:
                raise ValueError("paired cleaning outcomes use different camera poses")
            normalized_run["duration_s"] = receipt["execution"]["duration_s"]
            normalized_run["path_length_m"] = receipt["trajectory"][
                "actual_odometry_distance_m"
            ]
            normalized_run["litter_coverage"] = outcome["litter_coverage"]
        candidate = pair["candidate"]
        if candidate.get("energy_calibration_sha256") != energy_calibration_sha256 or candidate.get(
            "planner_energy_coefficients"
        ) != calibration_payload.get("coefficients"):
            raise ValueError("paired-route candidate differs from accepted energy calibration")
        candidate_planner = validate_planner_identity(
            candidate.get("planner_identity"), verify_implementation=verify_sources
        )
        if candidate_planner.get("planner_id") != accepted_planner.get("planner_id"):
            raise ValueError("paired-route candidate planner identities differ")
        if candidate_planner.get("planner_id") != run_evidence["planner_identity"].get("planner_id"):
            raise ValueError("paired-route candidate differs from its supervised run report")
        normalized_pairs.append(normalized_pair)
    cleaning_strata = {
        "materials": sorted(observed_cleaning_materials),
        "surface_conditions": sorted(observed_cleaning_surface_conditions),
    }
    if (
        payload.get("cleaning_strata") != cleaning_strata
        or support.get("cleaning_materials") != len(observed_cleaning_materials)
        or support.get("cleaning_surface_conditions")
        != len(observed_cleaning_surface_conditions)
    ):
        raise ValueError("paired-route cleaning diversity differs from source evidence")
    raw_logs = payload.get("raw_logs")
    if not isinstance(raw_logs, dict):
        raise ValueError("paired-route raw logs are missing")
    normalized_raw_logs: dict[str, list[dict[str, Any]]] = {}
    for kind in ("bms", "safety"):
        rows = raw_logs.get(kind)
        if not isinstance(rows, list) or len(rows) < 2 * ROUTE_ENERGY_LIMITS["minimum_pairs"]:
            raise ValueError(f"paired-route raw {kind} logs are incomplete")
        normalized_raw_logs[kind] = [
            _verify_bound_file(row, label=f"paired-route raw {kind} log") if verify_sources else row
            for row in rows
        ]
        identities = {
            (str(row.get("path")), str(row.get("sha256")))
            for row in normalized_raw_logs[kind]
        }
        if len(identities) != len(normalized_raw_logs[kind]):
            raise ValueError(f"paired-route raw {kind} logs are reused across runs")
        if [(row["path"], row["sha256"]) for row in normalized_raw_logs[kind]] != source_raw[kind]:
            raise ValueError(f"paired-route raw {kind} report differs from source")
    run_rows = raw_logs.get("sequence_runs")
    if not isinstance(run_rows, list) or len(run_rows) < 2 * ROUTE_ENERGY_LIMITS["minimum_pairs"]:
        raise ValueError("paired-route supervised sequence reports are incomplete")
    normalized_raw_logs["sequence_runs"] = [
        _verify_bound_file(row, label="paired-route supervised sequence run")
        if verify_sources else row
        for row in run_rows
    ]
    run_identities = [
        (row["path"], row["sha256"]) for row in normalized_raw_logs["sequence_runs"]
    ]
    if len(set(run_identities)) != len(run_identities) or run_identities != source_raw["sequence_runs"]:
        raise ValueError("paired-route supervised sequence reports are reused or differ from source")
    receipt_rows = raw_logs.get("execution_receipts")
    if not isinstance(receipt_rows, list) or len(receipt_rows) < 2 * ROUTE_ENERGY_LIMITS["minimum_pairs"]:
        raise ValueError("paired-route execution receipts are incomplete")
    normalized_raw_logs["execution_receipts"] = [
        _verify_bound_file(row, label="paired-route execution receipt")
        if verify_sources else row
        for row in receipt_rows
    ]
    receipt_identities = [
        (row["path"], row["sha256"])
        for row in normalized_raw_logs["execution_receipts"]
    ]
    if (
        len(set(receipt_identities)) != len(receipt_identities)
        or receipt_identities != source_raw["execution_receipts"]
    ):
        raise ValueError("paired-route execution receipts are reused or differ from source")
    outcome_rows = raw_logs.get("cleaning_outcomes")
    if not isinstance(outcome_rows, list) or len(outcome_rows) < 2 * ROUTE_ENERGY_LIMITS["minimum_pairs"]:
        raise ValueError("paired-route cleaning outcomes are incomplete")
    normalized_raw_logs["cleaning_outcomes"] = [
        _verify_bound_file(row, label="paired-route cleaning outcome")
        if verify_sources else row
        for row in outcome_rows
    ]
    outcome_identities = [
        (row["path"], row["sha256"])
        for row in normalized_raw_logs["cleaning_outcomes"]
    ]
    if (
        len(set(outcome_identities)) != len(outcome_identities)
        or outcome_identities != source_raw["cleaning_outcomes"]
    ):
        raise ValueError("paired-route cleaning outcomes are reused or differ from source")
    analysis = payload.get("analysis")
    if not isinstance(analysis, dict) or int(analysis.get("bootstrap_repetitions", 0)) < (
        ROUTE_ENERGY_LIMITS["minimum_bootstrap_repetitions"]
    ):
        raise ValueError("paired-route bootstrap analysis is insufficient")
    from .route_trial_analysis import analyze_paired_route_trials
    reproduced = analyze_paired_route_trials(
        normalized_pairs,
        minimum_pairs=int(gates["minimum_pairs"]),
        minimum_energy_reduction=float(gates["minimum_energy_reduction"]),
        maximum_time_increase=float(gates["maximum_time_increase"]),
        minimum_litter_coverage=float(gates["minimum_litter_coverage"]),
        maximum_coverage_drop=float(gates["maximum_coverage_drop"]),
        minimum_order_fraction=float(gates["minimum_order_fraction"]),
        bootstrap_repetitions=int(analysis["bootstrap_repetitions"]),
        seed=int(analysis["seed"]),
    )
    for field in ("pairs", "order", "energy_reduction", "time_change", "coverage_change"):
        if reproduced[field] != payload.get(field):
            raise ValueError(f"paired-route {field} differs from reproduced analysis")
    _validate_report_identity(payload, "acceptance_id")
    return {
        "path": str(report_path.resolve()),
        "sha256": sha256_file(report_path.resolve()),
        "schema": payload["schema"],
        "acceptance_id": payload["acceptance_id"],
        "evidence_scope": payload["evidence_scope"],
        "qualified": True,
        "pairs": payload["pairs"],
        "support": support,
        "energy_reduction": reduction,
        "time_change": payload.get("time_change"),
        "coverage_change": payload.get("coverage_change"),
        "gates": gates,
        "input": source,
        "bound_evidence": {
            "energy_calibration": calibration,
            "board_acceptance": board,
        },
        "raw_logs": normalized_raw_logs,
        "planner_identity": accepted_planner,
    }
