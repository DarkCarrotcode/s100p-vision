from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from .deployment_evidence import validate_s100p_deployment_manifest
from .dynamic_tracking import DynamicTrackerConfig
from .energy_evidence import (
    build_planner_identity,
    validate_target_energy_calibration,
    validate_target_route_energy_acceptance,
)
from .geometry import CameraModel, GroundPlane, Pose2D
from .ground_plane import GroundPlaneBufferConfig
from .mapping import GridConfig, SemanticOccupancyGrid
from .mcu import export_plan, validate_ack_log
from .pipeline import PerceptionPipeline
from .planning import EnergyAwarePlanner, PlannerConfig, RoutePlan
from .pose_buffer import PoseBufferConfig
from .sequence import SequenceProcessor
from .safety import SpatialSafetyEnvelope
from .speed_calibration import MOTION_PROFILE_SCHEMA, validate_target_motion_profile
from .surface_inference import (
    OnnxTraversableSurfaceModel,
    S100PHbmTraversableSurfaceModel,
)
from .tiled_mapping import TiledSemanticMap
from .types import Detection
from .visualize import annotate


CANDIDATE_PLITTER_V1_CLASSES = (
    "candidate_plastic",
    "candidate_pile",
    "candidate_face_mask",
    "bin",
)


def _search_model_contract(args: argparse.Namespace) -> tuple[tuple[str, ...], str]:
    contract = getattr(args, "search_model_contract", "sweepable-litter")
    if contract == "sweepable-litter":
        return ("litter",), "litter_search"
    if contract == "candidate-plitter-v1":
        return CANDIDATE_PLITTER_V1_CLASSES, "candidate_search"
    raise ValueError(f"unsupported search model contract: {contract}")


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _read_ground_plane(path: str | None, *, required: bool) -> GroundPlane:
    if path is None:
        if required:
            raise ValueError("a ground-plane file is required for this mapping run")
        return GroundPlane()
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("ground-plane JSON must be an object")
    if "ground_plane_sample" in payload:
        payload = payload["ground_plane_sample"]
    elif "plane" in payload:
        payload = payload["plane"]
    if payload is None:
        raise ValueError("ground-plane report is not qualified and contains no released plane")
    if not isinstance(payload, dict):
        raise ValueError("ground-plane payload must be an object")
    plane = GroundPlane.from_dict(payload)
    plane.validate(
        maximum_tilt_deg=20.0,
        maximum_abs_offset_m=0.30,
        minimum_confidence=0.80,
    )
    return plane


def effective_infer_map_score(args: argparse.Namespace) -> float:
    """Avoid discarding detections already accepted by a model-specific gate."""
    thresholds = [float(args.min_score)]
    if args.leaf_model:
        thresholds.append(float(args.leaf_min_score))
    if args.obstacle_model:
        thresholds.append(float(args.obstacle_min_score))
    if getattr(args, "road_hazard_model", None):
        thresholds.append(float(args.road_hazard_min_score))
    return min(thresholds)


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_provenance(
    role: str,
    locator: str,
    *,
    runtime_backend: str | None = None,
    model_protocol: str | None = None,
    detector=None,
) -> dict:
    path = Path(locator)
    if path.is_file():
        resolved = path.resolve()
        result = {
            "role": role,
            "locator": str(resolved),
            "sha256": _file_sha256(resolved),
            "artifact_format": resolved.suffix.lower().lstrip("."),
        }
    else:
        result = {"role": role, "locator": locator, "sha256": None}
    if runtime_backend is not None:
        result["runtime_backend"] = runtime_backend
    if model_protocol is not None:
        result["model_protocol"] = model_protocol
    runtime_contract = getattr(detector, "runtime_contract", None)
    if callable(runtime_contract):
        contract = runtime_contract()
        serialized = json.dumps(
            contract,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        result["runtime_contract"] = contract
        result["runtime_contract_sha256"] = hashlib.sha256(serialized).hexdigest()
    return result


def _load_frozen_thresholds(path: str) -> tuple[dict[str, float], dict]:
    resolved = Path(path).resolve()
    payload = _read_json(str(resolved))
    if not isinstance(payload, dict) or payload.get("schema") != "sanitation-frozen-thresholds/1":
        raise ValueError("threshold file has an unsupported schema")
    if payload.get("selection_split") != "val":
        raise ValueError("deployment thresholds must be frozen on validation")
    raw = payload.get("classes")
    expected = {"litter", "leaf", "static_obstacle", "dynamic_obstacle"}
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError(f"threshold classes must be exactly {sorted(expected)}")
    thresholds = {name: float(value) for name, value in raw.items()}
    if any(not 0.0 < value < 1.0 for value in thresholds.values()):
        raise ValueError("all frozen thresholds must be between zero and one")
    provenance = {
        "path": str(resolved),
        "sha256": _file_sha256(resolved),
        "schema": payload["schema"],
        "selection_split": payload["selection_split"],
        "dataset_fingerprint_sha256": payload.get("dataset_fingerprint_sha256"),
        "model_provenance": payload.get("model_provenance"),
        "constraints_met": payload.get("constraints_met"),
        "validation_frames": payload.get("validation_frames"),
    }
    return thresholds, provenance


_TARGET_ACCEPTANCE_MINIMUMS = {
    "minimum_test_frames": 1000,
    "minimum_empty_frames": 100,
    "minimum_dynamic_instances": 100,
    "minimum_instances_per_class": 100,
    "minimum_test_capture_groups": 10,
    "minimum_test_sessions": 3,
    "minimum_test_routes": 3,
    "minimum_class_capture_groups": 3,
    "minimum_condition_frames": 50,
    "minimum_condition_capture_groups": 3,
    "minimum_condition_garbage_instances": 20,
    "minimum_condition_obstacle_instances": 10,
    "minimum_condition_empty_frames": 10,
    "minimum_distance_instances": 50,
    "minimum_distance_capture_groups": 3,
    "required_metric": 0.95,
    "minimum_per_class_recall": 0.90,
    "minimum_condition_precision": 0.90,
    "minimum_condition_recall": 0.90,
    "minimum_obstacle_iou": 0.50,
}
_TARGET_ACCEPTANCE_MAXIMUMS = {
    "maximum_fp_per_1000_frames": 50.0,
    "maximum_condition_empty_fp_per_1000_frames": 50.0,
}
_TARGET_ACCEPTANCE_CONDITIONS = {"backlight", "wet", "leaf_pile", "shadow"}
_TARGET_ACCEPTANCE_DISTANCE_BUCKETS = {"0-3m", "3-6m", "6-10m"}


def _load_target_perception_acceptance(
    path: str,
    *,
    thresholds_path: str,
    frozen_thresholds: dict[str, float],
    threshold_provenance: dict,
    deployed_models: list[dict],
) -> dict:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = _read_json(str(resolved))
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == "sanitation-target-vehicle-acceptance/2"
        and payload.get("profile") == "acceptance"
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("passed") is True
    ):
        raise ValueError(
            "target_vehicle requires a passed sanitation-target-vehicle-acceptance/2 report"
        )
    checks = payload.get("checks")
    if not isinstance(checks, dict) or not checks or any(
        value is not True for value in checks.values()
    ):
        raise ValueError("target perception acceptance contains failed or invalid checks")
    required_check_names = {
        "garbage_precision", "garbage_recall", "garbage_f1",
        "litter_recall", "leaf_recall",
        "leaf_mask_precision", "leaf_mask_recall", "leaf_mask_f1",
        "combined_obstacle_iou", "static_obstacle_recall",
        "dynamic_obstacle_recall", "garbage_fp_per_1000_frames",
        "empty_road_fp_per_1000_frames", "release_provenance",
        "thresholds_frozen_on_validation", "predictions_exact_test_set",
        "ground_truth_exact_test_set", "minimum_test_frames",
        "minimum_empty_frames", "minimum_dynamic_instances",
        "capture_provenance_complete", "capture_fingerprint_covers_provenance",
        "minimum_test_capture_groups", "minimum_test_sessions",
        "minimum_test_routes", "garbage_distance_complete",
    }
    for class_name in ("litter", "leaf", "static_obstacle", "dynamic_obstacle"):
        required_check_names.add(f"minimum_{class_name}_instances")
        required_check_names.add(f"minimum_{class_name}_capture_groups")
    for bucket in _TARGET_ACCEPTANCE_DISTANCE_BUCKETS:
        required_check_names.update({
            f"distance_{bucket}_minimum_instances",
            f"distance_{bucket}_minimum_capture_groups",
            f"distance_{bucket}_recall",
        })
    for condition in _TARGET_ACCEPTANCE_CONDITIONS:
        required_check_names.update({
            f"condition_{condition}_minimum_frames",
            f"condition_{condition}_minimum_capture_groups",
            f"condition_{condition}_minimum_garbage_instances",
            f"condition_{condition}_minimum_obstacle_instances",
            f"condition_{condition}_minimum_empty_frames",
            f"condition_{condition}_garbage_precision",
            f"condition_{condition}_garbage_recall",
            f"condition_{condition}_obstacle_recall",
            f"condition_{condition}_obstacle_iou",
            f"condition_{condition}_empty_fp_per_1000_frames",
        })
    missing_checks = sorted(required_check_names - set(checks))
    if missing_checks:
        raise ValueError(
            f"target perception acceptance lacks strict checks: {missing_checks}"
        )
    fingerprint = threshold_provenance.get("dataset_fingerprint_sha256")
    if payload.get("dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("target perception acceptance dataset differs from thresholds")
    raw_thresholds = payload.get("thresholds")
    if not isinstance(raw_thresholds, dict) or set(raw_thresholds) != set(frozen_thresholds):
        raise ValueError("target perception acceptance thresholds are incomplete")
    try:
        accepted_thresholds = {
            name: float(value) for name, value in raw_thresholds.items()
        }
    except (TypeError, ValueError) as error:
        raise ValueError("target perception acceptance thresholds are invalid") from error
    if accepted_thresholds != frozen_thresholds:
        raise ValueError("target perception acceptance thresholds differ from deployment")
    requirements = payload.get("acceptance_requirements")
    if not isinstance(requirements, dict):
        raise ValueError("target perception acceptance requirements are missing")
    for name, floor in _TARGET_ACCEPTANCE_MINIMUMS.items():
        value = requirements.get(name)
        if not (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= float(floor)
        ):
            raise ValueError(
                f"target perception acceptance weakens required minimum: {name}"
            )
    for name, ceiling in _TARGET_ACCEPTANCE_MAXIMUMS.items():
        value = requirements.get(name)
        if not (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and 0.0 <= float(value) <= float(ceiling)
        ):
            raise ValueError(
                f"target perception acceptance weakens required maximum: {name}"
            )
    distance_buckets = payload.get("required_distance_buckets")
    if not isinstance(distance_buckets, list) or not _TARGET_ACCEPTANCE_DISTANCE_BUCKETS.issubset(
        set(distance_buckets)
    ):
        raise ValueError("target perception acceptance lacks required distance buckets")
    condition_slices = payload.get("condition_slices")
    if not isinstance(condition_slices, dict) or not _TARGET_ACCEPTANCE_CONDITIONS.issubset(
        set(condition_slices)
    ):
        raise ValueError("target perception acceptance lacks required condition slices")
    independence = payload.get("dataset_independence")
    class_counts = payload.get("class_instance_counts")
    class_groups = payload.get("class_capture_group_counts")
    required_classes = {"litter", "leaf", "static_obstacle", "dynamic_obstacle"}
    def integer_at_least(value, minimum: int) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= minimum

    if not (
        integer_at_least(
            payload.get("test_frames"),
            _TARGET_ACCEPTANCE_MINIMUMS["minimum_test_frames"],
        )
        and integer_at_least(
            payload.get("empty_garbage_frames"),
            _TARGET_ACCEPTANCE_MINIMUMS["minimum_empty_frames"],
        )
        and integer_at_least(
            payload.get("dynamic_obstacle_instances"),
            _TARGET_ACCEPTANCE_MINIMUMS["minimum_dynamic_instances"],
        )
        and isinstance(independence, dict)
        and integer_at_least(independence.get("capture_groups"), 10)
        and integer_at_least(independence.get("sessions"), 3)
        and integer_at_least(independence.get("routes"), 3)
        and isinstance(class_counts, dict)
        and set(class_counts) == required_classes
        and all(integer_at_least(value, 100) for value in class_counts.values())
        and isinstance(class_groups, dict)
        and set(class_groups) == required_classes
        and all(integer_at_least(value, 3) for value in class_groups.values())
    ):
        raise ValueError("target perception acceptance evidence support is insufficient")
    provenance = payload.get("provenance")
    thresholds_digest = _file_sha256(Path(thresholds_path).resolve())
    frozen_models = threshold_provenance.get("model_provenance")
    if not (
        isinstance(provenance, dict)
        and provenance.get("valid") is True
        and provenance.get("problems") == []
        and provenance.get("thresholds_sha256") == thresholds_digest
        and provenance.get("runtime_backend") == "s100p-hbm"
        and provenance.get("model_provenance") == frozen_models
    ):
        raise ValueError(
            "target perception acceptance provenance differs from frozen validation/test"
        )
    required_roles = {"litter_search", "leaf_coverage", "obstacle_semantic"}
    deployed = {
        row.get("role"): row for row in deployed_models
        if row.get("role") in required_roles
    }
    if not isinstance(frozen_models, dict) or set(frozen_models) != required_roles:
        raise ValueError("target perception acceptance lacks three frozen HBM models")
    if set(deployed) != required_roles:
        raise ValueError("target deployment lacks three perception HBM models")
    for role in sorted(required_roles):
        expected = frozen_models[role]
        current = deployed[role]
        if not isinstance(expected, dict) or any(
            expected.get(name) != current.get(name)
            for name in (
                "sha256", "runtime_backend", "model_protocol",
                "runtime_contract_sha256",
            )
        ):
            raise ValueError(
                f"target perception acceptance model differs from deployment: {role}"
            )
    return {
        "path": str(resolved),
        "sha256": _file_sha256(resolved),
        "schema": payload["schema"],
        "profile": payload["profile"],
        "evidence_scope": payload["evidence_scope"],
        "passed": True,
        "dataset_fingerprint_sha256": fingerprint,
        "test_frames": payload["test_frames"],
        "empty_garbage_frames": payload["empty_garbage_frames"],
        "dataset_independence": independence,
        "checks": checks,
        "acceptance_requirements": requirements,
        "provenance": provenance,
    }


_BOARD_ACCEPTANCE_MINIMUMS = {
    "min_fps": 15.0,
    "min_duration_s": 60.0,
    "min_vision_events": 300.0,
    "mode_d_min_duration_s": 7200.0,
}
_BOARD_ACCEPTANCE_MAXIMUMS = {
    "max_p99_ms": 100.0,
    "max_drop_rate": 0.05,
    "max_temperature_c": 85.0,
    "max_vision_memory_mb": 1024.0,
    "max_memory_growth_mb_per_hour": 50.0,
    "max_fault_response_ms": 1000.0,
    "max_concurrent_p99_regression_ms": 25.0,
    "max_frame_age_ms": 200.0,
    "max_obstacle_age_ms": 250.0,
    "max_pose_age_ms": 150.0,
    "max_ground_plane_age_ms": 150.0,
    "max_dynamic_tracking_p99_ms": 10.0,
    "max_frame_queue_depth": 1.0,
}


def _load_target_board_acceptance(
    path: str,
    *,
    thresholds_path: str,
    perception_acceptance: dict,
    surface_evidence: dict,
    deployed_models: list[dict],
) -> dict:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = _read_json(str(resolved))
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == "sanitation-s100p-acceptance/7"
        and payload.get("profile") == "acceptance"
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("passed") is True
        and payload.get("matrix_complete") is True
    ):
        raise ValueError(
            "target_vehicle requires a passed sanitation-s100p-acceptance/7 A-E report"
        )
    cross_checks = payload.get("cross_mode_checks")
    if not (
        isinstance(cross_checks, dict)
        and set(cross_checks) == {
            "mode_C_p99_regression_vs_A", "mode_D_p99_regression_vs_A"
        }
        and all(value is True for value in cross_checks.values())
    ):
        raise ValueError("S100P acceptance lacks passed A/C/D concurrency comparisons")
    modes = payload.get("modes")
    if not isinstance(modes, list) or {
        row.get("mode") for row in modes if isinstance(row, dict)
    } != set("ABCDE") or any(
        not isinstance(row, dict)
        or row.get("profile") != "acceptance"
        or row.get("passed") is not True
        or not isinstance(row.get("checks"), dict)
        or not row["checks"]
        or any(value is not True for value in row["checks"].values())
        for row in modes
    ):
        raise ValueError("S100P acceptance A-E modes are incomplete or failed")
    common_mode_checks = {
        "vision_p99_ms", "effective_fps", "drop_rate", "temperature_c",
        "vision_memory_mb", "minimum_vision_events", "minimum_duration_s",
        "timestamps_monotonic", "freshness_telemetry",
        "bounded_latest_frame_queue", "scheduler_modes_valid",
        "published_frame_age_p99", "authorized_obstacle_age_p99",
        "authorized_pose_age_p99", "no_stale_frame_published",
        "stale_evidence_blocks_motion", "ground_plane_age_values_valid",
        "authorized_ground_plane_age_p99", "dynamic_prediction_telemetry_valid",
        "dynamic_tracking_p99_ms",
    }
    per_mode_checks = {
        "A": {"resource_utilization_telemetry"},
        "B": {"llm_idle_residency", "llm_first_response"},
        "C": {"llm_generation_telemetry"},
        "D": {
            "llm_generation_telemetry", "mapping_and_recording_enabled",
            "throttling_telemetry", "memory_growth_mb_per_hour",
        },
        "E": {
            "fault_camera_disconnect", "fault_model_error", "fault_queue_overflow",
        },
    }
    for mode in modes:
        missing = (
            common_mode_checks | per_mode_checks[str(mode["mode"])]
        ) - set(mode["checks"])
        if missing:
            raise ValueError(
                f"S100P acceptance mode {mode['mode']} lacks strict checks: {sorted(missing)}"
            )
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("S100P acceptance gates are missing")
    for name, floor in _BOARD_ACCEPTANCE_MINIMUMS.items():
        value = gates.get(name)
        if not (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= floor
        ):
            raise ValueError(f"S100P acceptance weakens required minimum: {name}")
    for name, ceiling in _BOARD_ACCEPTANCE_MAXIMUMS.items():
        value = gates.get(name)
        if not (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and 0.0 <= float(value) <= ceiling
        ):
            raise ValueError(f"S100P acceptance weakens required maximum: {name}")
    if gates.get("require_ground_plane_evidence") is not True or gates.get(
        "require_dynamic_prediction_evidence"
    ) is not True:
        raise ValueError("S100P acceptance lacks production geometry/tracking evidence")
    deployment_checks = payload.get("deployment_checks")
    if deployment_checks != {
        "manifest_present": True,
        "all_events_bound_to_manifest": True,
    }:
        raise ValueError("S100P acceptance events are not bound to one deployment manifest")
    events = payload.get("events")
    if not isinstance(events, dict):
        raise ValueError("S100P acceptance lacks source event-log provenance")
    events_path = Path(str(events.get("path", ""))).resolve()
    if not events_path.is_file() or _file_sha256(events_path) != events.get("sha256"):
        raise ValueError("S100P acceptance event log is missing or changed")
    deployment_reference = payload.get("deployment_manifest")
    if not isinstance(deployment_reference, dict):
        raise ValueError("S100P acceptance lacks deployment manifest provenance")
    deployment_path = Path(str(deployment_reference.get("path", ""))).resolve()
    if not deployment_path.is_file() or _file_sha256(deployment_path) != (
        deployment_reference.get("sha256")
    ):
        raise ValueError("S100P deployment manifest is missing or changed")
    deployment_payload = _read_json(str(deployment_path))
    deployment = validate_s100p_deployment_manifest(
        deployment_payload, manifest_path=deployment_path, verify_files=True
    )
    if deployment_reference.get("manifest_id") != deployment["manifest_id"]:
        raise ValueError("S100P deployment manifest identity differs from acceptance")
    inputs = deployment.get("inputs_sha256")
    if not isinstance(inputs, dict) or inputs != {
        "thresholds": _file_sha256(Path(thresholds_path).resolve()),
        "perception_acceptance": perception_acceptance.get("sha256"),
        "surface_test_evaluation": surface_evidence.get("sha256"),
    }:
        raise ValueError("S100P deployment evidence inputs differ from target run")
    expected_models = deployment["vision_models"]
    current_models = {
        row.get("role"): row for row in deployed_models
        if row.get("role") in expected_models
    }
    if "traversable_surface" not in current_models:
        surface_model = surface_evidence.get("model_provenance")
        if isinstance(surface_model, dict):
            current_models["traversable_surface"] = {
                "role": "traversable_surface", **surface_model
            }
    if set(current_models) != set(expected_models):
        raise ValueError("target run does not contain the A-E accepted vision model bundle")
    for role, expected in expected_models.items():
        current = current_models[role]
        if any(
            expected.get(name) != current.get(name)
            for name in (
                "sha256", "runtime_backend", "model_protocol",
                "runtime_contract_sha256",
            )
        ):
            raise ValueError(f"A-E accepted model differs from target run: {role}")
    return {
        "path": str(resolved),
        "sha256": _file_sha256(resolved),
        "schema": payload["schema"],
        "profile": payload["profile"],
        "evidence_scope": payload["evidence_scope"],
        "passed": True,
        "gates": gates,
        "matrix_complete": True,
        "cross_mode_checks": cross_checks,
        "deployment_manifest": deployment_reference,
        "board": deployment["board"],
        "qwen_model": deployment["qwen_model"],
        "vision_models": expected_models,
        "events": events,
    }


def _load_target_energy_calibration(path: str) -> dict:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return validate_target_energy_calibration(
        _read_json(str(resolved)), report_path=resolved, verify_sources=True
    )


def _load_target_route_energy_acceptance(
    path: str,
    *,
    energy_calibration: dict,
    board_acceptance: dict,
    planner_identity: dict,
) -> dict:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return validate_target_route_energy_acceptance(
        _read_json(str(resolved)),
        report_path=resolved,
        energy_calibration_sha256=energy_calibration["sha256"],
        board_acceptance_sha256=board_acceptance["sha256"],
        planner_identity=planner_identity,
        verify_sources=True,
    )


def _load_candidate_thresholds(
    path: str,
    model_path: str,
    *,
    allow_unqualified: bool,
) -> tuple[dict[str, float], dict]:
    resolved = Path(path).resolve()
    payload = _read_json(str(resolved))
    if not isinstance(payload, dict) or payload.get("schema") != "sanitation-candidate-thresholds/1":
        raise ValueError("candidate threshold file has an unsupported schema")
    if payload.get("selection_split") != "val":
        raise ValueError("candidate thresholds must be selected on validation only")
    model = Path(model_path).resolve()
    if not model.is_file():
        raise ValueError("candidate threshold provenance requires a local model file")
    if payload.get("model_sha256") != _file_sha256(model):
        raise ValueError("candidate threshold model hash does not match the selected model")
    raw = payload.get("classes")
    if not isinstance(raw, dict) or tuple(raw) != CANDIDATE_PLITTER_V1_CLASSES:
        raise ValueError(
            "candidate threshold classes/order must exactly match candidate-plitter-v1"
        )
    thresholds = {}
    constraints = {}
    for name in CANDIDATE_PLITTER_V1_CLASSES:
        row = raw[name]
        if not isinstance(row, dict):
            raise ValueError(f"candidate threshold row is invalid: {name}")
        value = float(row.get("threshold"))
        if not 0.0 < value < 1.0:
            raise ValueError(f"candidate threshold must be between zero and one: {name}")
        thresholds[name] = value
        constraints[name] = row.get("constraint_met") is True
    all_met = all(constraints.values()) and payload.get("all_recall_constraints_met") is True
    if not all_met and not allow_unqualified:
        failed = [name for name, passed in constraints.items() if not passed]
        raise ValueError(
            "candidate validation recall constraints are unmet for "
            f"{failed}; use --allow-unqualified-candidate-thresholds only for software smoke tests"
        )
    return thresholds, {
        "path": str(resolved),
        "sha256": _file_sha256(resolved),
        "schema": payload["schema"],
        "selection_split": payload["selection_split"],
        "model_sha256": payload["model_sha256"],
        "constraints_met": constraints,
        "all_recall_constraints_met": all_met,
        "qualified_override": bool(not all_met and allow_unqualified),
        "scope": payload.get("scope"),
    }


def _runtime_summary(values: list[float]) -> dict:
    if not values:
        return {"frames": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(float(value) for value in values)

    def percentile(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(len(ordered) - 1, lower + 1)
        blend = position - lower
        return ordered[lower] * (1.0 - blend) + ordered[upper] * blend

    return {
        "frames": len(ordered),
        "mean_ms": sum(ordered) / len(ordered),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "max_ms": ordered[-1],
    }


def _build_image_detector(args: argparse.Namespace):
    from .detectors import (
        CompositeDetector,
        LabelMappingDetector,
        NearFieldCascadeDetector,
        OnnxLeafCoverageDetector,
        S100PHbmDetector,
        S100PHbmLeafCoverageDetector,
        UltralyticsDetector,
    )

    search_class_names, search_role = _search_model_contract(args)
    if search_role == "candidate_search" and args.leaf_model:
        raise ValueError(
            "candidate-plitter-v1 cannot drive the sweepable leaf refinement model; "
            "promote candidate evidence only through the explicit three-gate workflow"
        )
    if args.runtime_backend == "s100p-hbm":
        litter_detector = S100PHbmDetector(
            args.model,
            class_names=search_class_names,
            confidence=args.min_score,
            iou=args.nms_iou,
        )
    else:
        litter_detector = UltralyticsDetector(
            args.model, confidence=args.min_score, iou=args.nms_iou, image_size=args.image_size
        )
        if search_role == "candidate_search" and litter_detector.class_names != search_class_names:
            raise ValueError(
                "candidate model class names/order do not match the fixed candidate-plitter-v1 contract: "
                f"expected {search_class_names}, got {litter_detector.class_names}"
            )
    detector = litter_detector
    models = [
        _model_provenance(
            search_role, args.model, runtime_backend=args.runtime_backend,
            model_protocol="yolo-detect",
            detector=litter_detector,
        )
    ]
    if args.leaf_model:
        leaf_protocol = getattr(args, "leaf_model_protocol", "yolo-seg")
        if args.runtime_backend == "s100p-hbm":
            if leaf_protocol == "semantic-logits":
                leaf_segmenter = S100PHbmLeafCoverageDetector(
                    args.leaf_model,
                    confidence=args.leaf_min_score,
                )
            else:
                leaf_segmenter = S100PHbmDetector(
                    args.leaf_model,
                    class_names=("leaf",),
                    confidence=args.leaf_min_score,
                    iou=args.nms_iou,
                    segmentation=True,
                )
        elif leaf_protocol == "semantic-logits":
            leaf_segmenter = OnnxLeafCoverageDetector(
                args.leaf_model, confidence=args.leaf_min_score
            )
        else:
            leaf_segmenter = UltralyticsDetector(
                args.leaf_model,
                confidence=args.leaf_min_score,
                iou=args.nms_iou,
                image_size=args.image_size,
            )
        detector = NearFieldCascadeDetector(
            litter_detector,
            leaf_segmenter,
            trigger_bottom_fraction=args.leaf_trigger_bottom_fraction,
            iou=args.nms_iou,
        )
        models.append(
            _model_provenance(
                "leaf_coverage", args.leaf_model,
                runtime_backend=args.runtime_backend,
                model_protocol=leaf_protocol,
                detector=leaf_segmenter,
            )
        )
    if args.obstacle_model:
        if args.runtime_backend == "s100p-hbm":
            obstacle_detector = S100PHbmDetector(
                args.obstacle_model,
                class_names=("static_obstacle", "dynamic_obstacle"),
                confidence=args.obstacle_min_score,
                iou=args.nms_iou,
                segmentation=True,
            )
        else:
            obstacle_detector = UltralyticsDetector(
                args.obstacle_model,
                confidence=args.obstacle_min_score,
                iou=args.nms_iou,
                image_size=args.image_size,
            )
        detector = CompositeDetector([detector, obstacle_detector], iou=args.nms_iou)
        models.append(
            _model_provenance(
                "obstacle_semantic", args.obstacle_model,
                runtime_backend=args.runtime_backend,
                model_protocol="yolo-seg",
                detector=obstacle_detector,
            )
        )
    if getattr(args, "road_hazard_model", None):
        if args.runtime_backend == "s100p-hbm":
            raw_road_hazard_detector = S100PHbmDetector(
                args.road_hazard_model,
                class_names=("road_hazard",),
                confidence=args.road_hazard_min_score,
                iou=args.nms_iou,
                segmentation=True,
                source_crop_fraction=(0.0, 0.25, 1.0, 1.0),
            )
        else:
            raw_road_hazard_detector = UltralyticsDetector(
                args.road_hazard_model,
                confidence=args.road_hazard_min_score,
                iou=args.nms_iou,
                image_size=args.road_hazard_image_size,
                source_crop_fraction=(0.0, 0.25, 1.0, 1.0),
            )
            if raw_road_hazard_detector.class_names != ("road_hazard",):
                raise ValueError(
                    "research road-hazard model must emit exactly one class named road_hazard"
                )
        road_hazard_detector = LabelMappingDetector(
            raw_road_hazard_detector, {"road_hazard": "static_obstacle"}
        )
        detector = CompositeDetector([detector, road_hazard_detector], iou=args.nms_iou)
        models.append(
            _model_provenance(
                "road_hazard_research",
                args.road_hazard_model,
                runtime_backend=args.runtime_backend,
                model_protocol="yolo-seg-label-mapped-to-static",
                detector=raw_road_hazard_detector,
            )
        )
    return detector, models


def _planner_safety_kwargs(args: argparse.Namespace) -> dict:
    if getattr(args, "safety_envelope", None):
        envelope = SpatialSafetyEnvelope.load(args.safety_envelope)
        if not envelope.qualified_for_target_vehicle and not args.allow_unqualified_safety_envelope:
            raise ValueError(
                "safety envelope is not qualified for the target vehicle; "
                "use --allow-unqualified-safety-envelope only for software smoke tests"
            )
    else:
        envelope = SpatialSafetyEnvelope(
            vehicle_radius_m=args.vehicle_radius,
            safety_margin_m=args.safety_margin,
            perception_mapping_error_m=args.perception_mapping_error,
            vehicle_localization_error_m=args.vehicle_localization_error,
            control_tracking_error_m=args.control_tracking_error,
            dynamic_motion_allowance_m=args.dynamic_motion_allowance,
            provenance={"source": "command_line"},
        )
    return {
        "vehicle_radius_m": envelope.vehicle_radius_m,
        "safety_margin_m": envelope.safety_margin_m,
        "perception_mapping_error_m": envelope.perception_mapping_error_m,
        "vehicle_localization_error_m": envelope.vehicle_localization_error_m,
        "control_tracking_error_m": envelope.control_tracking_error_m,
        "dynamic_motion_allowance_m": envelope.dynamic_motion_allowance_m,
        "safety_provenance": envelope.provenance,
    }


def _planner_motion_kwargs(args: argparse.Namespace) -> dict:
    report_path = getattr(args, "motion_profile_limits", None)
    if report_path:
        path = Path(report_path).resolve()
        report = _read_json(str(path))
        validated = validate_target_motion_profile(report, report_path=path)
        limits = validated["planner_limits"]
        provenance = {
            "schema": MOTION_PROFILE_SCHEMA,
            "evidence_scope": validated["evidence_scope"],
            "qualified": True,
            "report_path": str(path),
            "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "report_id": validated["report_id"],
            "input_sha256": validated["input"]["sha256"],
        }
        return {
            "cleaning_speed_mps": float(limits["cleaning_speed_mps"]),
            "cautious_deceleration_mps2": float(limits["cautious_deceleration_mps2"]),
            "speed_command_latency_s": float(limits["speed_command_latency_s"]),
            "speed_profile_provenance": provenance,
        }
    if not bool(getattr(args, "allow_unqualified_motion_profile", False)):
        raise ValueError(
            "a qualified --motion-profile-limits report is required for vehicle planning; "
            "use --allow-unqualified-motion-profile only for software smoke tests"
        )
    return {
        "cleaning_speed_mps": float(args.cleaning_speed),
        "cautious_deceleration_mps2": float(args.cautious_deceleration),
        "speed_command_latency_s": float(args.speed_command_latency),
        "speed_profile_provenance": {
            "schema": MOTION_PROFILE_SCHEMA,
            "evidence_scope": "development",
            "qualified": False,
            "source": "command_line_placeholders",
        },
    }


def _add_safety_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--safety-envelope",
        help="Versioned sanitation-spatial-safety-envelope/1 JSON; when set, it overrides the six direct clearance arguments",
    )
    command.add_argument(
        "--allow-unqualified-safety-envelope", action="store_true",
        help="Software smoke only; never enable for vehicle motion",
    )
    command.add_argument("--vehicle-radius", type=float, default=0.35)
    command.add_argument("--safety-margin", type=float, default=0.25)
    command.add_argument("--perception-mapping-error", type=float, default=0.0)
    command.add_argument("--vehicle-localization-error", type=float, default=0.0)
    command.add_argument("--control-tracking-error", type=float, default=0.0)
    command.add_argument("--dynamic-motion-allowance", type=float, default=0.0)


def replay(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    camera = CameraModel.from_dict(_read_json(args.camera))
    camera.validate()
    detections = [Detection.from_dict(item) for item in _read_json(args.detections)]
    grid = SemanticOccupancyGrid(GridConfig())
    pipeline = PerceptionPipeline(
        camera,
        grid,
        min_score=args.min_score,
        class_thresholds=getattr(args, "_candidate_class_thresholds", {}),
    )
    pose = Pose2D(args.pose_x, args.pose_y, args.pose_yaw)
    ground_plane = _read_ground_plane(
        getattr(args, "ground_plane", None),
        required=bool(getattr(args, "require_ground_plane", False)),
    )
    projected = pipeline.process(
        detections,
        pose,
        ground_plane=ground_plane,
        timestamp_s=getattr(args, "timestamp_s", None),
    )
    annotate(args.image, str(output / "annotated.png"), detections, projected)
    grid.render(str(output / "occupancy.png"))
    grid.save(str(output / "grid.npz"))
    payload = {
        "camera_horizon_y": camera.ground_horizon_y(ground_plane),
        "ground_plane": ground_plane.to_dict(),
        "projected": projected,
        "map": grid.metadata(),
        "candidate_thresholds": getattr(args, "_candidate_threshold_provenance", None),
    }
    with open(output / "map.json", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"accepted": len(projected), "output": str(output.resolve())}, ensure_ascii=False))


def infer(args: argparse.Namespace) -> None:
    if args.search_model_contract == "candidate-plitter-v1" and args.timestamp_s is None:
        raise ValueError("candidate-plitter-v1 inference requires --timestamp-s")
    if args.search_model_contract == "candidate-plitter-v1":
        if not args.candidate_thresholds:
            raise ValueError("candidate-plitter-v1 inference requires --candidate-thresholds")
        values, provenance = _load_candidate_thresholds(
            args.candidate_thresholds,
            args.model,
            allow_unqualified=args.allow_unqualified_candidate_thresholds,
        )
        args._candidate_class_thresholds = values
        args._candidate_threshold_provenance = provenance
        args.min_score = min(values.values())
    detector, _ = _build_image_detector(args)
    detections = detector.predict(args.image)
    temporary = Path(args.output) / "detections.json"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps([d.to_dict() for d in detections], indent=2), encoding="utf-8")
    args.detections = str(temporary)
    # Each detector has already applied its own gate. The replay/map layer must
    # not silently re-filter leaf or obstacle detections with the litter gate.
    args.min_score = effective_infer_map_score(args)
    replay(args)


def plan_route(args: argparse.Namespace) -> None:
    grid = SemanticOccupancyGrid.load(args.grid)
    config = PlannerConfig(
        **_planner_safety_kwargs(args),
        cruise_speed_mps=args.cruise_speed,
        cautious_speed_mps=args.cautious_speed,
        **_planner_motion_kwargs(args),
        cautious_gap_merge_m=args.cautious_gap_merge,
        litter_threshold=args.litter_map_threshold,
        minimum_litter_observations=args.minimum_litter_observations,
        route_beam_width=args.route_beam_width,
        route_search_mode=args.route_search_mode,
        route_exact_max_targets=args.route_exact_max_targets,
        time_priority_wh_per_s=args.time_priority,
    )
    planner = EnergyAwarePlanner(grid, config)
    pose = Pose2D(args.pose_x, args.pose_y, args.pose_yaw)
    route = planner.plan(pose)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "plan.json").write_text(json.dumps(route.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    planner.render_plan(route, str(output / "planned_map.png"))
    print(json.dumps(route.to_dict()["summary"], ensure_ascii=False))


def process_sequence(args: argparse.Namespace) -> None:
    hardware_scope = args.evidence_scope in {"supervised_trial", "target_vehicle"}
    if args.evidence_scope == "supervised_trial":
        if not args.supervised_trial_id or not args.supervised_trial_id.strip():
            raise ValueError("supervised_trial sequence requires --supervised-trial-id")
        if args.route_energy_acceptance:
            raise ValueError("supervised_trial must not claim a completed route-energy acceptance")
    elif args.supervised_trial_id:
        raise ValueError("--supervised-trial-id is only valid with supervised_trial scope")
    sequence_output = Path(args.output).resolve()
    if hardware_scope and sequence_output.exists() and (
        not sequence_output.is_dir() or any(sequence_output.iterdir())
    ):
        raise ValueError("refusing to overwrite a non-empty hardware sequence output")
    camera_payload = _read_json(args.camera)
    camera = CameraModel.from_dict(camera_payload)
    camera.validate()
    threshold_provenance = None
    perception_acceptance = None
    board_acceptance = None
    energy_calibration = None
    route_energy_acceptance = None
    candidate_thresholds = None
    if args.search_model_contract == "candidate-plitter-v1" and args.thresholds:
        raise ValueError(
            "candidate-plitter-v1 cannot use sweepable-litter frozen thresholds; "
            "use --min-score for development candidate collection"
        )
    if hardware_scope and args.search_model_contract == "candidate-plitter-v1":
        raise ValueError(
            "public pLitter candidate pretraining is not qualified for target_vehicle motion"
        )
    if hardware_scope and args.road_hazard_model:
        raise ValueError(
            "LostAndFound-derived road-hazard models are non-commercial research-only and "
            "cannot be used for supervised_trial or target_vehicle evidence"
        )
    if args.search_model_contract == "candidate-plitter-v1":
        if not args.model or not args.candidate_thresholds:
            raise ValueError(
                "candidate-plitter-v1 sequence requires --model and --candidate-thresholds"
            )
        candidate_thresholds, threshold_provenance = _load_candidate_thresholds(
            args.candidate_thresholds,
            args.model,
            allow_unqualified=args.allow_unqualified_candidate_thresholds,
        )
        args.min_score = min(candidate_thresholds.values())
    if args.thresholds:
        frozen_thresholds, threshold_provenance = _load_frozen_thresholds(args.thresholds)
        args.min_score = frozen_thresholds["litter"]
        args.leaf_min_score = frozen_thresholds["leaf"]
        args.obstacle_min_score = min(
            frozen_thresholds["static_obstacle"],
            frozen_thresholds["dynamic_obstacle"],
        )
        litter_map_threshold = min(
            frozen_thresholds["litter"], frozen_thresholds["leaf"]
        ) * args.litter_confirmation_hits
    else:
        frozen_thresholds = None
        litter_map_threshold = args.litter_map_threshold
    detector = None
    models: list[dict] = []
    if args.model:
        detector, models = _build_image_detector(args)
        map_min_score = effective_infer_map_score(args)
    else:
        if args.leaf_model or args.obstacle_model or args.road_hazard_model:
            raise ValueError(
                "--leaf-model/--obstacle-model/--road-hazard-model require the litter SEARCH --model"
            )
        map_min_score = (
            min(frozen_thresholds.values())
            if frozen_thresholds is not None
            else args.min_score
        )
    surface_model = None
    if args.surface_model:
        if hardware_scope and args.surface_model_backend != "s100p-hbm":
            raise ValueError(
                "public ONNX surface inference is development-only and cannot satisfy target_vehicle evidence"
            )
        if args.surface_model_backend == "onnxruntime":
            if not args.surface_model_verification:
                raise ValueError("ONNX --surface-model requires --surface-model-verification")
            surface_model = OnnxTraversableSurfaceModel(
                args.surface_model, args.surface_model_verification
            )
        else:
            if args.surface_model_verification:
                raise ValueError("HBM surface inference uses target evidence, not an ONNX verification report")
            if args.surface_threshold is None:
                raise ValueError("HBM --surface-model requires --surface-threshold")
            surface_model = S100PHbmTraversableSurfaceModel(
                args.surface_model, threshold=args.surface_threshold
            )
        models.append(_model_provenance(
            "traversable_surface",
            args.surface_model,
            runtime_backend=surface_model.runtime_backend,
            model_protocol="semantic-logits",
            detector=surface_model,
        ))
    elif args.surface_model_verification:
        raise ValueError("--surface-model-verification requires --surface-model")
    if hardware_scope:
        calibration = camera_payload.get("_calibration", {}) if isinstance(camera_payload, dict) else {}
        if not (
            isinstance(calibration, dict)
            and calibration.get("qualified") is True
            and calibration.get("evidence_scope") == "target_vehicle"
        ):
            raise ValueError(
                "target_vehicle sequence requires a qualified target-vehicle camera calibration"
            )
        if not args.require_ground_plane:
            raise ValueError("target_vehicle sequence requires --require-ground-plane")
        if args.runtime_backend != "s100p-hbm":
            raise ValueError(
                "target_vehicle sequence requires --runtime-backend s100p-hbm"
            )
        if detector is None or not models or any(item["sha256"] is None for item in models):
            raise ValueError(
                "target_vehicle recorded-route inference requires local, hashable model files"
            )
        if frozen_thresholds is None:
            raise ValueError("target_vehicle sequence requires validation-frozen --thresholds")
        fingerprint = threshold_provenance.get("dataset_fingerprint_sha256")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("target_vehicle threshold file lacks a dataset fingerprint")
        constraints = threshold_provenance.get("constraints_met")
        if not isinstance(constraints, dict) or set(constraints) != {
            "litter", "leaf", "static_obstacle", "dynamic_obstacle"
        }:
            raise ValueError(
                "target_vehicle threshold file lacks complete validation constraints"
            )
        failed_constraints = sorted(
            label for label, passed in constraints.items() if passed is not True
        )
        if failed_constraints:
            raise ValueError(
                "target_vehicle validation recall constraint is unmet for: "
                f"{failed_constraints}"
            )
        validation_frames = threshold_provenance.get("validation_frames")
        if not isinstance(validation_frames, int) or validation_frames <= 0:
            raise ValueError(
                "target_vehicle threshold file lacks a positive validation frame count"
            )
        required_roles = {"litter_search", "leaf_coverage", "obstacle_semantic"}
        deployed_model_hashes = {
            item["role"]: item["sha256"]
            for item in models if item["role"] in required_roles
        }
        frozen_model_rows = threshold_provenance.get("model_provenance")
        if not isinstance(frozen_model_rows, dict):
            raise ValueError("target_vehicle threshold file lacks frozen model provenance")
        frozen_model_hashes = {
            role: row.get("sha256") if isinstance(row, dict) else None
            for role, row in frozen_model_rows.items()
        }
        if (
            set(deployed_model_hashes) != required_roles
            or set(frozen_model_hashes) != required_roles
            or deployed_model_hashes != frozen_model_hashes
        ):
            raise ValueError(
                "target_vehicle model files do not match the validation-frozen threshold provenance"
            )
        frozen_backends = {
            role: row.get("runtime_backend") if isinstance(row, dict) else None
            for role, row in frozen_model_rows.items()
        }
        if set(frozen_backends) != required_roles or any(
            backend != args.runtime_backend for backend in frozen_backends.values()
        ):
            raise ValueError(
                "target_vehicle runtime backend does not match validation-frozen provenance"
            )
        deployed_protocols = {
            item["role"]: item.get("model_protocol")
            for item in models if item["role"] in required_roles
        }
        frozen_protocols = {
            role: row.get("model_protocol") if isinstance(row, dict) else None
            for role, row in frozen_model_rows.items()
        }
        if (
            set(frozen_protocols) != required_roles
            or any(not isinstance(value, str) for value in frozen_protocols.values())
            or deployed_protocols != frozen_protocols
        ):
            raise ValueError(
                "target_vehicle model protocols do not match validation-frozen provenance"
            )
        deployed_contracts = {
            item["role"]: item.get("runtime_contract_sha256")
            for item in models if item["role"] in required_roles
        }
        frozen_contracts = {
            role: row.get("runtime_contract_sha256") if isinstance(row, dict) else None
            for role, row in frozen_model_rows.items()
        }
        for role, row in frozen_model_rows.items():
            contract = row.get("runtime_contract") if isinstance(row, dict) else None
            digest = frozen_contracts.get(role)
            if not isinstance(contract, dict) or contract.get("schema") != (
                "sanitation-s100p-hbm-runtime-contract/1"
            ):
                raise ValueError(
                    f"target_vehicle frozen HBM runtime contract is invalid: {role}"
                )
            serialized = json.dumps(
                contract,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            if digest != hashlib.sha256(serialized).hexdigest():
                raise ValueError(
                    f"target_vehicle frozen HBM runtime contract hash is invalid: {role}"
                )
        if (
            any(not isinstance(value, str) or len(value) != 64 for value in deployed_contracts.values())
            or any(not isinstance(value, str) or len(value) != 64 for value in frozen_contracts.values())
            or deployed_contracts != frozen_contracts
        ):
            raise ValueError(
                "target_vehicle HBM runtime contracts do not match validation-frozen provenance"
            )
        if not args.perception_acceptance:
            raise ValueError(
                "target_vehicle sequence requires a passed frozen-test --perception-acceptance"
            )
        perception_acceptance = _load_target_perception_acceptance(
            args.perception_acceptance,
            thresholds_path=args.thresholds,
            frozen_thresholds=frozen_thresholds,
            threshold_provenance=threshold_provenance,
            deployed_models=models,
        )
        if not args.board_acceptance:
            raise ValueError(
                "target_vehicle sequence requires a passed S100P/Qwen --board-acceptance"
            )
        if not args.energy_calibration:
            raise ValueError(
                "target_vehicle sequence requires a qualified --energy-calibration"
            )
        if args.evidence_scope == "target_vehicle" and not args.route_energy_acceptance:
            raise ValueError(
                "target_vehicle sequence requires a qualified --route-energy-acceptance"
            )
        energy_calibration = _load_target_energy_calibration(args.energy_calibration)
    local_grid_config = GridConfig(
        width_m=args.local_map_size,
        height_m=args.local_map_size,
        resolution_m=args.grid_resolution,
        static_confirmation_hits=args.static_confirmation_hits,
        static_confirmation_window_s=args.static_confirmation_window,
        static_clear_visible_misses=args.static_clear_visible_misses,
        litter_confirmation_hits=args.litter_confirmation_hits,
        litter_confirmation_window_s=args.litter_confirmation_window,
        litter_confirmation_radius_m=args.litter_confirmation_radius,
        candidate_litter_ttl_s=args.candidate_litter_ttl,
    )
    tiled_map = None
    global_map_output = None
    if args.global_map_input or args.global_map_output:
        if not args.global_map_output:
            raise ValueError("--global-map-input requires a new --global-map-output checkpoint")
        global_map_output = Path(args.global_map_output).resolve()
        if global_map_output.exists() and any(global_map_output.iterdir()):
            raise ValueError("refusing to overwrite a non-empty global-map output directory")
        if args.global_map_input:
            global_map_input = Path(args.global_map_input).resolve()
            if global_map_input == global_map_output:
                raise ValueError("global-map output must not overwrite the input checkpoint")
            tiled_map = TiledSemanticMap.load(global_map_input)
            requested = asdict(local_grid_config)
            existing = asdict(tiled_map.grid_template)
            for name in ("width_m", "height_m", "origin_x_m", "origin_y_m"):
                requested.pop(name)
                existing.pop(name)
            if requested != existing:
                raise ValueError(
                    "sequence grid semantics differ from the input global-map checkpoint"
                )
        else:
            tiled_map = TiledSemanticMap(
                tile_size_m=args.global_map_tile_size,
                anchor_x_m=args.global_map_anchor_x,
                anchor_y_m=args.global_map_anchor_y,
                grid_template=local_grid_config,
            )

    planner_config = PlannerConfig(
        **_planner_safety_kwargs(args),
        cruise_speed_mps=args.cruise_speed,
        cautious_speed_mps=args.cautious_speed,
        **_planner_motion_kwargs(args),
        cautious_gap_merge_m=args.cautious_gap_merge,
        minimum_litter_observations=args.minimum_litter_observations,
        route_beam_width=args.route_beam_width,
        route_search_mode=args.route_search_mode,
        route_exact_max_targets=args.route_exact_max_targets,
        time_priority_wh_per_s=args.time_priority,
        litter_threshold=litter_map_threshold,
        **({} if energy_calibration is None else energy_calibration["coefficients"]),
    )
    processor = SequenceProcessor(
        camera,
        grid_config=local_grid_config,
        planner_config=planner_config,
        pose_buffer_config=PoseBufferConfig(
            maximum_interpolation_gap_s=args.max_pose_interpolation_gap,
            maximum_extrapolation_s=args.max_pose_extrapolation,
            maximum_linear_speed_mps=args.max_pose_linear_speed,
            maximum_angular_speed_deg_s=args.max_pose_angular_speed,
        ),
        ground_plane_buffer_config=GroundPlaneBufferConfig(
            maximum_interpolation_gap_s=args.max_ground_plane_interpolation_gap,
            maximum_extrapolation_s=args.max_ground_plane_extrapolation,
            maximum_normal_rate_deg_s=args.max_ground_plane_normal_rate,
            maximum_tilt_deg=args.max_ground_plane_tilt,
            maximum_abs_offset_m=args.max_ground_plane_offset,
            minimum_confidence=args.min_ground_plane_confidence,
        ),
        require_ground_plane=args.require_ground_plane,
        require_traversable_mask=hardware_scope,
        minimum_litter_traversable_fraction=args.minimum_litter_traversable_fraction,
        dynamic_tracker_config=DynamicTrackerConfig(
            confirmation_hits=args.dynamic_confirmation_hits,
            track_timeout_s=args.dynamic_track_timeout,
            maximum_association_distance_m=args.dynamic_association_distance,
            maximum_speed_mps=args.dynamic_maximum_speed,
            velocity_smoothing=args.dynamic_velocity_smoothing,
            prediction_horizon_s=args.dynamic_prediction_horizon,
            prediction_step_s=args.dynamic_prediction_step,
            base_uncertainty_radius_m=args.dynamic_base_uncertainty,
            uncertainty_growth_mps=args.dynamic_uncertainty_growth,
        ),
        predict_dynamic_obstacles=args.predict_dynamic_obstacles,
        detector=detector,
        surface_model=surface_model,
        class_thresholds=frozen_thresholds or candidate_thresholds,
        min_score=map_min_score,
        tiled_map=tiled_map,
        tiled_source_prefix=f"sequence-{_file_sha256(args.manifest)[:16]}",
        tiled_roll_margin_m=args.global_map_roll_margin,
    )
    planner_identity = build_planner_identity(planner_config)
    records, route = processor.process_manifest(
        args.manifest,
        args.output,
        create_plan=bool(not args.no_plan and tiled_map is None),
    )
    if hardware_scope:
        board_acceptance = _load_target_board_acceptance(
            args.board_acceptance,
            thresholds_path=args.thresholds,
            perception_acceptance=perception_acceptance,
            surface_evidence=processor.traversable_surface_evidence,
            deployed_models=models,
        )
        if args.evidence_scope == "target_vehicle":
            route_energy_acceptance = _load_target_route_energy_acceptance(
                args.route_energy_acceptance,
                energy_calibration=energy_calibration,
                board_acceptance=board_acceptance,
                planner_identity=planner_identity,
            )
    output = Path(args.output).resolve()
    global_map_artifact = None
    if tiled_map is not None:
        global_manifest = tiled_map.save(global_map_output)
        global_litter_regions = tiled_map.confirmed_litter_regions(
            litter_threshold=planner_config.litter_threshold,
            minimum_litter_observations=planner_config.minimum_litter_observations,
        )
        global_map_artifact = {
            "path": str(global_manifest),
            "sha256": _file_sha256(global_manifest),
            "lineage_id": tiled_map.lineage_id,
            "revision": tiled_map.revision,
            "timestamp_s": tiled_map.timestamp_s,
            "coverage": tiled_map.coverage_summary(),
            "committed_windows": processor.tiled_commits,
            "confirmed_litter_catalog": {
                "region_count": len(global_litter_regions),
                "cell_count": sum(region.cell_count for region in global_litter_regions),
                "area_m2": round(sum(region.area_m2 for region in global_litter_regions), 9),
                "regions": [region.to_dict() for region in global_litter_regions[:100]],
                "truncated": len(global_litter_regions) > 100,
                "candidate_layer_excluded": True,
            },
        }
        if not args.no_plan:
            final_record = records[-1]
            if not (
                final_record["pose_sync"]["valid"]
                and final_record["ground_plane_sync"]["valid"]
                and final_record["pose"] is not None
            ):
                raise ValueError(
                    "cannot plan because the latest camera frame lacks synchronized pose or ground-plane evidence; "
                    f"global map checkpoint was saved at {global_manifest}"
                )
            final_pose = Pose2D(**final_record["pose"])
            planner = EnergyAwarePlanner(processor.grid, planner_config)
            route = planner.plan(final_pose)
            (output / "plan.json").write_text(
                json.dumps(route.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            planner.render_plan(route, str(output / "planned_map.png"))
    payload = {
        "frames": len(records),
        "pose_synchronized": sum(bool(item["pose_sync"]["valid"]) for item in records),
        "pose_rejected": sum(not bool(item["pose_sync"]["valid"]) for item in records),
        "ground_plane_synchronized": sum(bool(item["ground_plane_sync"]["valid"]) for item in records),
        "ground_plane_rejected": sum(not bool(item["ground_plane_sync"]["valid"]) for item in records),
        "traversable_surface_valid": sum(
            bool(item["traversable_surface"]["valid"]) for item in records
        ),
        "traversable_surface_rejected_litter": sum(
            len(item.get("surface_rejected", [])) for item in records
        ),
        "dynamic_prediction_frames": sum(
            bool(item.get("dynamic_tracking", {}).get("predictions"))
            for item in records
            if item.get("dynamic_tracking") is not None
        ),
        "accepted": sum(len(item["accepted"]) for item in records),
    }
    detection_labels: dict[str, int] = {}
    inference_runtimes = []
    for item in records:
        for label, count in item["detections"].get("labels", {}).items():
            detection_labels[label] = detection_labels.get(label, 0) + int(count)
        if item["detections"].get("runtime_ms") is not None:
            inference_runtimes.append(float(item["detections"]["runtime_ms"]))
    payload["detections_by_label"] = dict(sorted(detection_labels.items()))
    payload["inference_runtime"] = _runtime_summary(inference_runtimes)
    latest_evidence_valid = bool(
        records[-1]["pose_sync"]["valid"]
        and records[-1]["ground_plane_sync"]["valid"]
    )
    all_evidence_valid = all(
        item["pose_sync"]["valid"] and item["ground_plane_sync"]["valid"]
        for item in records
    )
    all_traversable_surface_valid = all(
        item["traversable_surface"]["valid"] for item in records
    )
    mcu_manifest = None
    if route is not None:
        route_payload = route.to_dict()
        payload["plan"] = route_payload["summary"]
        safety_qualified = bool(
            route_payload.get("safety_envelope", {})
            .get("provenance", {})
            .get("qualified_for_target_vehicle", False)
        )
        speed_qualified = bool(
            route_payload.get("speed_profile", {})
            .get("provenance", {})
            .get("qualified", False)
        )
    else:
        safety_qualified = False
        speed_qualified = False
    hardware_safety_authorized = bool(
        hardware_scope
        and route is not None
        and all_evidence_valid
        and latest_evidence_valid
        and safety_qualified
        and speed_qualified
        and all_traversable_surface_valid
        and processor.traversable_surface_evidence is not None
        and perception_acceptance is not None
        and board_acceptance is not None
        and energy_calibration is not None
    )
    supervised_trial_motion_authorized = bool(
        args.evidence_scope == "supervised_trial"
        and hardware_safety_authorized
    )
    target_vehicle_motion_authorized = bool(
        args.evidence_scope == "target_vehicle"
        and hardware_safety_authorized
        and route_energy_acceptance is not None
    )
    if args.mcu_output:
        authorized = (
            supervised_trial_motion_authorized
            if args.evidence_scope == "supervised_trial"
            else target_vehicle_motion_authorized
        )
        if hardware_scope and not authorized:
            raise ValueError(
                "refusing hardware MCU export because synchronized evidence or qualified safety/motion limits are missing"
            )
        if route is None:
            raise ValueError("cannot export MCU frames when planning is disabled")
        mcu_manifest = export_plan(route.to_dict(), args.mcu_output)
    report = {
        "schema": "sanitation-recorded-route-run/1",
        "evidence_scope": args.evidence_scope,
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": _file_sha256(args.manifest),
        "camera": str(Path(args.camera).resolve()),
        "camera_sha256": _file_sha256(args.camera),
        "models": models,
        "runtime_backend": args.runtime_backend,
        "thresholds": {
            "litter": args.min_score,
            "leaf": args.leaf_min_score if args.leaf_model else None,
            "obstacle": args.obstacle_min_score if args.obstacle_model else None,
            "map_min_score": map_min_score,
            "litter_map_evidence": litter_map_threshold,
            "provenance": threshold_provenance,
        },
        "summary": payload,
        "checks": {
            "latest_pose_and_ground_plane_valid": latest_evidence_valid,
            "all_pose_and_ground_plane_evidence_valid": all_evidence_valid,
            "safety_envelope_qualified": safety_qualified,
            "motion_profile_qualified": speed_qualified,
            "all_traversable_surface_masks_valid": all_traversable_surface_valid,
            "traversable_surface_evidence_qualified": bool(
                processor.traversable_surface_evidence is not None
            ),
            "perception_frozen_test_qualified": bool(
                perception_acceptance is not None
            ),
            "s100p_qwen_board_acceptance_qualified": bool(
                board_acceptance is not None
            ),
            "energy_calibration_qualified": bool(
                energy_calibration is not None
            ),
            "paired_route_energy_acceptance_qualified": bool(
                route_energy_acceptance is not None
            ),
            "all_planned_targets_reachable": bool(
                route is not None and not route.unreachable_target_ids
            ),
        },
        "target_vehicle_motion_authorized": target_vehicle_motion_authorized,
        "supervised_trial_motion_authorized": supervised_trial_motion_authorized,
        "supervised_trial": (
            {
                "trial_id": args.supervised_trial_id,
                "planner_id": planner_identity["planner_id"],
                "production_energy_claim_authorized": False,
            }
            if args.evidence_scope == "supervised_trial" else None
        ),
        "perception_acceptance": perception_acceptance,
        "board_acceptance": board_acceptance,
        "energy_calibration": energy_calibration,
        "route_energy_acceptance": route_energy_acceptance,
        "planner_energy_coefficients": {
            name: getattr(planner_config, name)
            for name in (
                "drive_energy_wh_per_m", "turn_energy_wh_per_rad",
                "idle_power_w", "cleaner_power_w",
            )
        },
        "planner_identity": planner_identity,
        "traversable_surface_evidence": processor.traversable_surface_evidence,
        "artifacts": {
            "grid": {
                "path": str(output / "grid.npz"),
                "sha256": _file_sha256(output / "grid.npz"),
            },
            "sequence_results": {
                "path": str(output / "sequence_results.json"),
                "sha256": _file_sha256(output / "sequence_results.json"),
            },
            "plan": None if route is None else {
                "path": str(output / "plan.json"),
                "sha256": _file_sha256(output / "plan.json"),
            },
            "mcu": mcu_manifest,
            "global_map": global_map_artifact,
        },
    }
    report["run_content_id"] = hashlib.sha256(json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    (output / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload["target_vehicle_motion_authorized"] = target_vehicle_motion_authorized
    payload["supervised_trial_motion_authorized"] = supervised_trial_motion_authorized
    if args.evidence_scope == "supervised_trial":
        payload["supervised_trial_id"] = args.supervised_trial_id
    if mcu_manifest is not None:
        payload["mcu"] = mcu_manifest
    print(json.dumps(payload, ensure_ascii=False))


def export_mcu(args: argparse.Namespace) -> None:
    manifest = export_plan(_read_json(args.plan), args.output)
    print(json.dumps(manifest, ensure_ascii=False))


def commit_cleaning(args: argparse.Namespace) -> None:
    grid_path = Path(args.grid).resolve()
    plan_path = Path(args.plan).resolve()
    output = Path(args.output).resolve()
    receipt_path = output.with_suffix(output.suffix + ".commit.json")
    if output.suffix.lower() != ".npz":
        raise ValueError("cleaning output must use the .npz extension")
    if output == grid_path:
        raise ValueError("cleaning commit output must not overwrite the input grid")
    if output.exists() or receipt_path.exists():
        raise ValueError("refusing to overwrite an existing cleaning commit artifact")
    plan_payload = _read_json(str(plan_path))
    grid = SemanticOccupancyGrid.load(str(grid_path))
    plan = RoutePlan.from_dict(plan_payload)
    if args.evidence_scope == "target_vehicle":
        plan.verify_plan_id()
    if grid.revision < plan.source_map_revision:
        raise ValueError("input grid predates the plan source map revision")
    if grid.lineage_id != plan.source_map_lineage_id:
        raise ValueError("input grid does not share the plan map lineage")
    if args.cleaning_radius is not None and not abs(
        float(args.cleaning_radius) - plan.cleaning_radius_m
    ) <= 1e-9:
        raise ValueError("--cleaning-radius does not match the radius frozen in the plan")
    if args.ack_log and args.target_id:
        raise ValueError("use either --ack-log or development-only --target-id, not both")
    if args.evidence_scope == "target_vehicle" and not args.ack_log:
        raise ValueError("target_vehicle cleaning commit requires a binary --ack-log")

    ack_path = Path(args.ack_log).resolve() if args.ack_log else None
    acknowledgements = []
    target_ids: list[int]
    checkpoint_commands: dict[int, int] = {}
    if ack_path is not None:
        if not ack_path.is_file():
            raise ValueError(f"ACK log is missing: {ack_path}")
        acknowledgements, target_ids = validate_ack_log(
            plan_payload, ack_path.read_bytes()
        )
        checkpoint_commands = {
            int(command["target_id"]): int(command["ack_after_command_id"])
            for command in plan_payload.get("commands", [])
            if command.get("action") == "target_reached"
            and command.get("commit_eligible") is True
        }
        if not target_ids:
            raise ValueError("ACK log has not completed a cleaning target checkpoint")
    else:
        target_ids = sorted(set(args.target_id or []))
        if not target_ids:
            raise ValueError("development cleaning commit requires --target-id")

    planner = EnergyAwarePlanner(
        grid,
        PlannerConfig(cleaning_radius_m=plan.cleaning_radius_m),
    )
    revision_before = grid.revision
    committed = []
    for target_id in target_ids:
        commit_id = None
        if ack_path is not None:
            command_id = checkpoint_commands[target_id]
            commit_id = f"{plan.plan_id}:command:{command_id}"
        committed.extend(
            planner.apply_cleaning_feedback(
                plan, [target_id], commit_id=commit_id
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(output))
    receipt = {
        "schema": "sanitation-cleaning-commit/1",
        "evidence_scope": args.evidence_scope,
        "plan_id": plan.plan_id,
        "plan_sha256": _file_sha256(plan_path),
        "source_map_revision": plan.source_map_revision,
        "source_map_lineage_id": plan.source_map_lineage_id,
        "input_grid": str(grid_path),
        "input_grid_sha256": _file_sha256(grid_path),
        "input_grid_revision": revision_before,
        "ack_log": None if ack_path is None else {
            "path": str(ack_path),
            "sha256": _file_sha256(ack_path),
            "frames": [asdict(ack) for ack in acknowledgements],
        },
        "committed": committed,
        "output": str(output),
        "output_sha256": _file_sha256(output),
        "output_grid_revision": grid.revision,
        "policy": (
            "Only plan-revision litter evidence is cleared. Later observations remain "
            "eligible for a second cleaning pass."
        ),
    }
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sanitation vision baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("replay", help="Replay JSON detections into the semantic grid")
    command.add_argument("--image", required=True)
    command.add_argument("--detections", required=True)
    command.add_argument("--camera", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--min-score", type=float, default=0.35)
    command.add_argument("--pose-x", type=float, default=0.0)
    command.add_argument("--pose-y", type=float, default=0.0)
    command.add_argument("--pose-yaw", type=float, default=0.0)
    command.add_argument("--ground-plane", help="Plane JSON or qualified fit report")
    command.add_argument("--require-ground-plane", action="store_true")
    command.add_argument(
        "--timestamp-s", type=float,
        help="Observation timestamp; required when replaying candidate_* detections",
    )
    command.set_defaults(handler=replay)
    command = subparsers.add_parser("infer", help="Run an Ultralytics model then update the semantic grid")
    command.add_argument("--image", required=True)
    command.add_argument("--model", required=True, help="Ultralytics .pt/.onnx model or known model alias")
    command.add_argument(
        "--search-model-contract",
        choices=("sweepable-litter", "candidate-plitter-v1"),
        default="sweepable-litter",
        help="Fixed output role contract; pLitter output remains candidate-only until explicit promotion",
    )
    command.add_argument(
        "--candidate-thresholds",
        help="Validation-only sanitation-candidate-thresholds/1 file for candidate-plitter-v1",
    )
    command.add_argument(
        "--allow-unqualified-candidate-thresholds", action="store_true",
        help="Software smoke only; permit a public candidate threshold report with failed recall gates",
    )
    command.add_argument(
        "--runtime-backend",
        choices=("ultralytics", "s100p-hbm"),
        default="ultralytics",
        help="Use training-host Ultralytics or the RDK S100/S100P hbm-runtime backend",
    )
    command.add_argument(
        "--obstacle-model",
        help="Optional second model for people/vehicles/obstacles; detections are fused before mapping",
    )
    command.add_argument(
        "--road-hazard-model",
        help="Optional research-only one-class road_hazard segmenter; output maps conservatively to static_obstacle",
    )
    command.add_argument(
        "--leaf-model",
        help="Optional near-field leaf/litter segmentation model, gated by the SEARCH detections",
    )
    command.add_argument(
        "--leaf-model-protocol",
        choices=("yolo-seg", "semantic-logits"),
        default="yolo-seg",
        help="Decode the leaf model as YOLO instances or background/leaf logits",
    )
    command.add_argument("--leaf-min-score", type=float, default=0.03)
    command.add_argument(
        "--leaf-trigger-bottom-fraction",
        type=float,
        default=0.60,
        help="Run the near segmenter when a SEARCH box bottom crosses this fraction of image height",
    )
    command.add_argument("--obstacle-min-score", type=float, default=0.20)
    command.add_argument("--road-hazard-min-score", type=float, default=0.20)
    command.add_argument("--road-hazard-image-size", type=int, default=1024)
    command.add_argument("--camera", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--min-score", type=float, default=0.11)
    command.add_argument("--nms-iou", type=float, default=0.55)
    command.add_argument("--image-size", type=int, default=640)
    command.add_argument("--pose-x", type=float, default=0.0)
    command.add_argument("--pose-y", type=float, default=0.0)
    command.add_argument("--pose-yaw", type=float, default=0.0)
    command.add_argument("--ground-plane", help="Plane JSON or qualified fit report")
    command.add_argument("--require-ground-plane", action="store_true")
    command.add_argument(
        "--timestamp-s", type=float,
        help="Observation timestamp; required for candidate-plitter-v1",
    )
    command.set_defaults(handler=infer)
    command = subparsers.add_parser("plan", help="Plan an energy-aware multi-litter route from a saved semantic grid")
    command.add_argument("--grid", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--pose-x", type=float, default=0.0)
    command.add_argument("--pose-y", type=float, default=0.0)
    command.add_argument("--pose-yaw", type=float, default=0.0)
    _add_safety_arguments(command)
    command.add_argument("--cruise-speed", type=float, default=1.20)
    command.add_argument("--cautious-speed", type=float, default=0.45)
    command.add_argument("--cleaning-speed", type=float, default=0.45)
    command.add_argument("--cautious-gap-merge", type=float, default=0.30)
    command.add_argument("--cautious-deceleration", type=float, default=0.80)
    command.add_argument("--speed-command-latency", type=float, default=0.15)
    command.add_argument("--motion-profile-limits")
    command.add_argument("--allow-unqualified-motion-profile", action="store_true")
    command.add_argument("--minimum-litter-observations", type=int, default=2)
    command.add_argument(
        "--litter-map-threshold", type=float, default=0.40,
        help="Accumulated temporal litter evidence required to create a cleaning target",
    )
    command.add_argument("--route-beam-width", type=int, default=4)
    command.add_argument(
        "--route-search-mode", choices=("auto", "beam", "exact"), default="auto",
        help="Use exact DP for small target sets in auto mode, otherwise bounded beam search",
    )
    command.add_argument("--route-exact-max-targets", type=int, default=4)
    command.add_argument(
        "--time-priority", type=float, default=0.02,
        help="Additional optimization penalty per second, balanced with estimated Wh",
    )
    command.set_defaults(handler=plan_route)
    command = subparsers.add_parser("sequence", help="Fuse timestamped detections and poses, then plan a cleaning route")
    command.add_argument("--manifest", required=True)
    command.add_argument("--camera", required=True)
    command.add_argument("--output", required=True)
    command.add_argument(
        "--evidence-scope",
        choices=("development", "supervised_trial", "target_vehicle"),
        default="development",
    )
    command.add_argument(
        "--supervised-trial-id",
        help=(
            "Unique commissioning run identifier; required only for supervised_trial "
            "and never authorizes a production energy-saving claim"
        ),
    )
    command.add_argument(
        "--model",
        help="Optional litter SEARCH model; when set, frames without detection JSON are inferred from image",
    )
    command.add_argument(
        "--search-model-contract",
        choices=("sweepable-litter", "candidate-plitter-v1"),
        default="sweepable-litter",
        help="Candidate pLitter outputs can populate only the expiring candidate layer",
    )
    command.add_argument(
        "--candidate-thresholds",
        help="Validation-only candidate threshold report; required for candidate-plitter-v1",
    )
    command.add_argument(
        "--allow-unqualified-candidate-thresholds", action="store_true",
        help="Software smoke only; never authorizes target-vehicle motion",
    )
    command.add_argument(
        "--runtime-backend",
        choices=("ultralytics", "s100p-hbm"),
        default="ultralytics",
    )
    command.add_argument("--leaf-model", help="Optional near-field leaf segmentation model")
    command.add_argument(
        "--leaf-model-protocol",
        choices=("yolo-seg", "semantic-logits"),
        default="yolo-seg",
    )
    command.add_argument("--obstacle-model", help="Optional static/dynamic obstacle segmentation model")
    command.add_argument(
        "--road-hazard-model",
        help="Development-only LostAndFound road_hazard model, mapped to static obstacle evidence",
    )
    command.add_argument("--road-hazard-min-score", type=float, default=0.20)
    command.add_argument("--road-hazard-image-size", type=int, default=1024)
    command.add_argument(
        "--surface-model",
        help="Development-only traversable-surface ONNX model; infers masks when a frame has none",
    )
    command.add_argument(
        "--surface-model-verification",
        help="Hash-binding ONNX equivalence report required by --surface-model",
    )
    command.add_argument(
        "--surface-model-backend",
        choices=("onnxruntime", "s100p-hbm"),
        default="onnxruntime",
    )
    command.add_argument(
        "--surface-threshold",
        type=float,
        help="Validation-frozen channel-1 threshold required for an S100P HBM surface model",
    )
    command.add_argument(
        "--thresholds",
        help="Validation-frozen sanitation-frozen-thresholds/1 file; required for target_vehicle",
    )
    command.add_argument(
        "--perception-acceptance",
        help=(
            "Passed sanitation-target-vehicle-acceptance/2 frozen-test report; "
            "required for target_vehicle"
        ),
    )
    command.add_argument(
        "--board-acceptance",
        help=(
            "Passed sanitation-s100p-acceptance/7 report for the exact four HBM "
            "and Qwen deployment; required for target_vehicle"
        ),
    )
    command.add_argument(
        "--energy-calibration",
        help=(
            "Qualified sanitation-energy-calibration/2 report whose measured "
            "coefficients replace planner defaults; required for target_vehicle"
        ),
    )
    command.add_argument(
        "--route-energy-acceptance",
        help=(
            "Qualified sanitation-paired-route-trials/2 report bound to the exact "
            "calibration and S100P/Qwen acceptance; required for target_vehicle"
        ),
    )
    command.add_argument("--min-score", type=float, default=0.35)
    command.add_argument("--leaf-min-score", type=float, default=0.03)
    command.add_argument("--obstacle-min-score", type=float, default=0.20)
    command.add_argument("--leaf-trigger-bottom-fraction", type=float, default=0.60)
    command.add_argument("--nms-iou", type=float, default=0.55)
    command.add_argument("--image-size", type=int, default=640)
    _add_safety_arguments(command)
    command.add_argument("--cruise-speed", type=float, default=1.20)
    command.add_argument("--cautious-speed", type=float, default=0.45)
    command.add_argument("--cleaning-speed", type=float, default=0.45)
    command.add_argument("--cautious-gap-merge", type=float, default=0.30)
    command.add_argument("--cautious-deceleration", type=float, default=0.80)
    command.add_argument("--speed-command-latency", type=float, default=0.15)
    command.add_argument("--motion-profile-limits")
    command.add_argument("--allow-unqualified-motion-profile", action="store_true")
    command.add_argument("--minimum-litter-observations", type=int, default=2)
    command.add_argument(
        "--grid-resolution", type=float, default=0.10,
        help="Local/global semantic grid resolution in metres per cell",
    )
    command.add_argument(
        "--local-map-size", type=float, default=40.0,
        help="Square rolling local-map and planning-window size in metres",
    )
    command.add_argument(
        "--global-map-input",
        help="Optional existing tiled-map checkpoint directory",
    )
    command.add_argument(
        "--global-map-output",
        help="New immutable tiled-map checkpoint directory; enables rolling global mapping",
    )
    command.add_argument("--global-map-tile-size", type=float, default=20.0)
    command.add_argument("--global-map-anchor-x", type=float, default=0.0)
    command.add_argument("--global-map-anchor-y", type=float, default=0.0)
    command.add_argument(
        "--global-map-roll-margin", type=float, default=5.0,
        help="Recenter before the vehicle comes this close to a local-map edge",
    )
    command.add_argument("--static-confirmation-hits", type=int, default=2)
    command.add_argument("--static-confirmation-window", type=float, default=1.0)
    command.add_argument("--static-clear-visible-misses", type=int, default=3)
    command.add_argument("--litter-confirmation-hits", type=int, default=2)
    command.add_argument("--litter-confirmation-window", type=float, default=1.0)
    command.add_argument("--litter-confirmation-radius", type=float, default=0.30)
    command.add_argument(
        "--candidate-litter-ttl", type=float, default=5.0,
        help="Seconds before unverified candidate litter evidence expires",
    )
    command.add_argument(
        "--litter-map-threshold", type=float, default=0.40,
        help="Development fallback; frozen class thresholds override this value",
    )
    command.add_argument("--route-beam-width", type=int, default=4)
    command.add_argument(
        "--route-search-mode", choices=("auto", "beam", "exact"), default="auto",
        help="Use exact DP for small target sets in auto mode, otherwise bounded beam search",
    )
    command.add_argument("--route-exact-max-targets", type=int, default=4)
    command.add_argument("--time-priority", type=float, default=0.02)
    command.add_argument("--max-pose-interpolation-gap", type=float, default=0.20)
    command.add_argument("--max-pose-extrapolation", type=float, default=0.05)
    command.add_argument("--max-pose-linear-speed", type=float, default=3.0)
    command.add_argument("--max-pose-angular-speed", type=float, default=180.0)
    command.add_argument("--require-ground-plane", action="store_true")
    command.add_argument("--max-ground-plane-interpolation-gap", type=float, default=0.20)
    command.add_argument("--max-ground-plane-extrapolation", type=float, default=0.05)
    command.add_argument("--max-ground-plane-normal-rate", type=float, default=90.0)
    command.add_argument("--max-ground-plane-tilt", type=float, default=20.0)
    command.add_argument("--max-ground-plane-offset", type=float, default=0.30)
    command.add_argument("--min-ground-plane-confidence", type=float, default=0.80)
    command.add_argument(
        "--minimum-litter-traversable-fraction",
        type=float,
        default=0.80,
        help="Required image-space surface support before litter enters the sweepable map",
    )
    command.add_argument("--predict-dynamic-obstacles", action="store_true")
    command.add_argument("--dynamic-confirmation-hits", type=int, default=2)
    command.add_argument("--dynamic-track-timeout", type=float, default=1.0)
    command.add_argument("--dynamic-association-distance", type=float, default=0.80)
    command.add_argument("--dynamic-maximum-speed", type=float, default=5.0)
    command.add_argument("--dynamic-velocity-smoothing", type=float, default=0.60)
    command.add_argument("--dynamic-prediction-horizon", type=float, default=2.0)
    command.add_argument("--dynamic-prediction-step", type=float, default=0.25)
    command.add_argument("--dynamic-base-uncertainty", type=float, default=0.25)
    command.add_argument("--dynamic-uncertainty-growth", type=float, default=0.20)
    command.add_argument("--no-plan", action="store_true")
    command.add_argument(
        "--mcu-output",
        help="Optionally encode the generated plan to CRC-protected 40-byte MCU frames",
    )
    command.set_defaults(handler=process_sequence)
    command = subparsers.add_parser("mcu-export", help="Encode a sanitation-mcu/1 plan as fixed-size CRC-protected frames")
    command.add_argument("--plan", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(handler=export_mcu)
    command = subparsers.add_parser(
        "clean-commit",
        help="Clear planned litter targets from a grid only after MCU clean-action acknowledgement",
    )
    command.add_argument("--grid", required=True)
    command.add_argument("--plan", required=True)
    command.add_argument(
        "--evidence-scope", choices=("development", "target_vehicle"), default="development"
    )
    command.add_argument(
        "--ack-log", help="Binary concatenation of ordered 24-byte MCU completion ACK frames"
    )
    command.add_argument(
        "--target-id", type=int, action="append",
        help="Development-only manual target selection; forbidden for target_vehicle evidence",
    )
    command.add_argument(
        "--cleaning-radius", type=float,
        help="Optional consistency assertion; the immutable plan value is always used",
    )
    command.add_argument("--output", required=True, help="New grid path; input is never overwritten implicitly")
    command.set_defaults(handler=commit_cleaning)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
