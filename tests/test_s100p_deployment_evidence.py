from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from sanitation_vision.cli import _load_target_board_acceptance
from sanitation_vision.deployment_evidence import validate_s100p_deployment_manifest
from tools.build_s100p_deployment_manifest import build_manifest
from tools.prepare_vehicle_video import sha256_file


ROLES = ("litter_search", "leaf_coverage", "obstacle_semantic")


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _contract(role: str) -> tuple[dict, str]:
    contract = {
        "schema": "sanitation-s100p-hbm-runtime-contract/1",
        "model_name": role,
    }
    digest = hashlib.sha256(json.dumps(
        contract, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    return contract, digest


def _fixture(tmp_path: Path):
    models = {}
    for role in (*ROLES, "traversable_surface"):
        path = tmp_path / f"{role}.hbm"
        path.write_bytes(role.encode())
        contract, contract_sha = _contract(role)
        models[role] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "runtime_backend": "s100p-hbm",
            "model_protocol": (
                "semantic-logits"
                if role in {"leaf_coverage", "traversable_surface"}
                else "yolo-seg" if role == "obstacle_semantic" else "yolo-detect"
            ),
            "runtime_contract": contract,
            "runtime_contract_sha256": contract_sha,
        }
    thresholds = tmp_path / "thresholds.json"
    threshold_payload = {
        "schema": "sanitation-frozen-thresholds/1",
        "selection_split": "val",
        "dataset_fingerprint_sha256": "a" * 64,
        "model_provenance": {role: models[role] for role in ROLES},
    }
    _write(thresholds, threshold_payload)
    perception_path = tmp_path / "perception.json"
    perception_payload = {
        "schema": "sanitation-target-vehicle-acceptance/2",
        "profile": "acceptance",
        "evidence_scope": "target_vehicle",
        "passed": True,
        "dataset_fingerprint_sha256": "a" * 64,
        "provenance": {
            "valid": True,
            "thresholds_sha256": sha256_file(thresholds),
            "model_provenance": threshold_payload["model_provenance"],
        },
    }
    _write(perception_path, perception_payload)
    surface_path = tmp_path / "surface_test.json"
    surface_payload = {
        "schema": "sanitation-traversable-surface-test-evaluation/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "dataset_fingerprint_sha256": "a" * 64,
        "model_provenance": models["traversable_surface"],
    }
    _write(surface_path, surface_payload)
    qwen = tmp_path / "qwen.gguf"
    qwen.write_bytes(b"exact-qwen-fixture")
    manifest_path = tmp_path / "deployment.json"
    manifest = build_manifest(
        thresholds, perception_path, surface_path, qwen, manifest_path,
        board_serial="S100P-TEST-001",
        rdk_os_version="4.0.4",
        openexplore_version="3.5.0",
        hbm_runtime_version="1.0.0",
        qwen_name="Qwen-fixture",
        qwen_quantization="Q4_K_M",
        qwen_context_length=4096,
        qwen_runtime="llama.cpp-fixture",
    )
    return {
        "models": models,
        "thresholds": thresholds,
        "perception_path": perception_path,
        "surface_path": surface_path,
        "qwen": qwen,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def test_deployment_manifest_binds_four_hbms_board_and_qwen(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    validated = validate_s100p_deployment_manifest(
        fixture["manifest"],
        manifest_path=fixture["manifest_path"],
        verify_files=True,
    )
    assert set(validated["vision_models"]) == {
        *ROLES, "traversable_surface"
    }
    assert validated["board"]["model"] == "RDK S100P"
    assert validated["qwen_model"]["sha256"] == sha256_file(fixture["qwen"])


def test_deployment_manifest_rejects_changed_qwen_artifact(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    fixture["qwen"].write_bytes(b"changed-qwen")
    with pytest.raises(ValueError, match="Qwen model artifact is missing or changed"):
        validate_s100p_deployment_manifest(
            fixture["manifest"],
            manifest_path=fixture["manifest_path"],
            verify_files=True,
        )


def test_deployment_manifest_rejects_tampered_identity(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    changed = copy.deepcopy(fixture["manifest"])
    changed["board"]["serial"] = "another-board"
    with pytest.raises(ValueError, match="manifest_id is invalid"):
        validate_s100p_deployment_manifest(
            changed, manifest_path=fixture["manifest_path"], verify_files=True
        )


def _board_fixture(tmp_path: Path):
    fixture = _fixture(tmp_path)
    deployment_sha = sha256_file(fixture["manifest_path"])
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({
        "deployment_manifest_sha256": deployment_sha,
        "mode": "A",
        "type": "vision",
    }), encoding="utf-8")
    gates = {
        "max_p99_ms": 100.0,
        "min_fps": 15.0,
        "max_drop_rate": 0.05,
        "max_temperature_c": 85.0,
        "max_vision_memory_mb": 1024.0,
        "min_duration_s": 60.0,
        "min_vision_events": 300.0,
        "mode_d_min_duration_s": 7200.0,
        "max_memory_growth_mb_per_hour": 50.0,
        "max_fault_response_ms": 1000.0,
        "max_concurrent_p99_regression_ms": 25.0,
        "max_frame_age_ms": 200.0,
        "max_obstacle_age_ms": 250.0,
        "max_pose_age_ms": 150.0,
        "require_ground_plane_evidence": True,
        "max_ground_plane_age_ms": 150.0,
        "require_dynamic_prediction_evidence": True,
        "max_dynamic_tracking_p99_ms": 10.0,
        "max_frame_queue_depth": 1.0,
    }
    report = {
        "schema": "sanitation-s100p-acceptance/7",
        "profile": "acceptance",
        "evidence_scope": "target_vehicle",
        "passed": True,
        "matrix_complete": True,
        "cross_mode_checks": {
            "mode_C_p99_regression_vs_A": True,
            "mode_D_p99_regression_vs_A": True,
        },
        "modes": [],
        "gates": gates,
        "deployment_checks": {
            "manifest_present": True,
            "all_events_bound_to_manifest": True,
        },
        "events": {"path": str(events), "sha256": sha256_file(events)},
        "deployment_manifest": {
            "path": str(fixture["manifest_path"]),
            "sha256": deployment_sha,
            "manifest_id": fixture["manifest"]["manifest_id"],
        },
    }
    report_path = tmp_path / "board_acceptance.json"
    common = {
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
    extras = {
        "A": {"resource_utilization_telemetry"},
        "B": {"llm_idle_residency", "llm_first_response"},
        "C": {"llm_generation_telemetry"},
        "D": {"llm_generation_telemetry", "mapping_and_recording_enabled",
              "throttling_telemetry", "memory_growth_mb_per_hour"},
        "E": {"fault_camera_disconnect", "fault_model_error", "fault_queue_overflow"},
    }
    report["modes"] = [
        {"mode": mode, "profile": "acceptance", "passed": True,
         "checks": {name: True for name in common | extras[mode]}}
        for mode in "ABCDE"
    ]
    _write(report_path, report)
    perception = {
        "sha256": sha256_file(fixture["perception_path"]),
    }
    surface = {
        "sha256": sha256_file(fixture["surface_path"]),
        "model_provenance": fixture["models"]["traversable_surface"],
    }
    deployed = [
        {"role": role, **fixture["models"][role]}
        for role in ROLES
    ]
    return fixture, report_path, report, perception, surface, deployed, events


def _load_board(values):
    fixture, report_path, _, perception, surface, deployed, _ = values
    return _load_target_board_acceptance(
        str(report_path),
        thresholds_path=str(fixture["thresholds"]),
        perception_acceptance=perception,
        surface_evidence=surface,
        deployed_models=deployed,
    )


def test_board_acceptance_binds_exact_deployment_and_event_log(tmp_path: Path) -> None:
    loaded = _load_board(_board_fixture(tmp_path))
    assert loaded["passed"] is True
    assert loaded["board"]["model"] == "RDK S100P"
    assert loaded["qwen_model"]["name"] == "Qwen-fixture"


def test_board_acceptance_rejects_weakened_fps_gate(tmp_path: Path) -> None:
    values = _board_fixture(tmp_path)
    values[2]["gates"]["min_fps"] = 5.0
    _write(values[1], values[2])
    with pytest.raises(ValueError, match="weakens required minimum: min_fps"):
        _load_board(values)


def test_board_acceptance_rejects_changed_event_log(tmp_path: Path) -> None:
    values = _board_fixture(tmp_path)
    values[6].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="event log is missing or changed"):
        _load_board(values)


def test_board_acceptance_rejects_missing_mode_specific_check(tmp_path: Path) -> None:
    values = _board_fixture(tmp_path)
    values[2]["modes"][2]["checks"].pop("llm_generation_telemetry")
    _write(values[1], values[2])
    with pytest.raises(ValueError, match="mode C lacks strict checks"):
        _load_board(values)


def test_board_acceptance_rejects_model_different_from_a_e_run(tmp_path: Path) -> None:
    values = _board_fixture(tmp_path)
    values[5][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="accepted model differs"):
        _load_board(values)
