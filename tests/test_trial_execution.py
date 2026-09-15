from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.energy_evidence import build_planner_identity
from sanitation_vision.mcu import encode_ack
from sanitation_vision.planning import PlannerConfig
from sanitation_vision.trial_execution import (
    analyze_supervised_trial_execution,
    validate_execution_receipt,
)
from tools.build_trial_execution_receipt import main as build_receipt


PLAN_ID = "0123456789abcdef"


def plan() -> dict:
    return {
        "protocol_version": "sanitation-mcu/1",
        "plan_id": PLAN_ID,
        "start": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
        "safety_envelope": {
            "control_tracking_error_m": 0.15,
            "vehicle_localization_error_m": 0.05,
        },
        "legs": [{
            "target": {"target_id": 1},
            "waypoints_xy_m": [[0.0, 0.0], [2.0, 0.0]],
        }],
        "commands": [
            {"id": 0, "action": "drive", "distance_m": 1.0, "speed_mps": 1.0,
             "cleaning": False, "requires_ack": True},
            {"id": 1, "action": "set_cleaner", "enabled": True, "requires_ack": True},
            {"id": 2, "action": "drive", "distance_m": 1.0, "speed_mps": 0.5,
             "cleaning": True, "requires_ack": True},
            {"id": 3, "action": "target_reached", "target_id": 1,
             "commit_eligible": True, "ack_after_command_id": 2,
             "ack_after_action": "drive", "requires_ack": False},
            {"id": 4, "action": "set_cleaner", "enabled": False, "requires_ack": True},
            {"id": 5, "action": "stop", "requires_ack": True},
        ],
    }


def ack_log() -> bytes:
    return b"".join([
        encode_ack(PLAN_ID, 0, "drive"),
        encode_ack(PLAN_ID, 1, "set_cleaner"),
        encode_ack(PLAN_ID, 2, "drive", cleaning=True),
        encode_ack(PLAN_ID, 4, "set_cleaner"),
        encode_ack(PLAN_ID, 5, "stop"),
    ])


def odometry(*, lateral_offset: float = 0.0) -> dict:
    return {
        "clock_id": "vehicle-monotonic-1",
        "samples": [
            {
                "timestamp_s": index * 0.2,
                "x_m": index * 0.2,
                "y_m": lateral_offset if 0 < index < 10 else 0.0,
                "yaw_deg": 0.0,
            }
            for index in range(11)
        ],
    }


def bms(*, clock_id: str = "vehicle-monotonic-1") -> dict:
    return {
        "clock_id": clock_id,
        "samples": [
            {"timestamp_s": index * 0.5, "voltage_v": 48.0, "current_a": 4.0}
            for index in range(5)
        ],
    }


def test_complete_ack_odometry_and_bms_execution_qualifies() -> None:
    report = analyze_supervised_trial_execution(
        plan(), ack_log(), odometry(), bms()
    )
    assert report["qualified"]
    assert report["execution"]["acknowledgements"] == 5
    assert report["execution"]["authorized_target_ids"] == [1]
    assert report["trajectory"]["actual_odometry_distance_m"] == pytest.approx(2.0)
    assert report["execution"]["energy_wh"] == pytest.approx(192.0 * 2.0 / 3600.0)


def test_ack_prefix_without_final_stop_cannot_prove_execution() -> None:
    report = analyze_supervised_trial_execution(
        plan(), ack_log()[:-24], odometry(), bms()
    )
    assert not report["qualified"]
    assert not report["checks"]["complete_hardware_ack_stream"]
    assert not report["checks"]["final_stop_acknowledged"]


def test_large_cross_track_detour_is_rejected() -> None:
    report = analyze_supervised_trial_execution(
        plan(), ack_log(), odometry(lateral_offset=0.4), bms()
    )
    assert not report["qualified"]
    assert not report["checks"]["p95_cross_track_within_budget"]
    assert not report["checks"]["odometry_distance_matches_commands"]


def test_bms_and_odometry_clock_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="same monotonic clock"):
        analyze_supervised_trial_execution(
            plan(), ack_log(), odometry(), bms(clock_id="another-clock")
        )


def _write_json(path: Path, payload) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_execution_receipt_tool_is_immutable_and_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan_path = tmp_path / "plan.json"
    plan_sha = _write_json(plan_path, plan())
    mcu_path = tmp_path / "mcu.bin"
    mcu_path.write_bytes(b"exact-downlink")
    mcu_sha = hashlib.sha256(mcu_path.read_bytes()).hexdigest()
    planner = build_planner_identity(PlannerConfig())
    trial_id = "pair-01-candidate"
    run_report = {
        "schema": "sanitation-recorded-route-run/1",
        "evidence_scope": "supervised_trial",
        "supervised_trial_motion_authorized": True,
        "target_vehicle_motion_authorized": False,
        "supervised_trial": {
            "trial_id": trial_id,
            "planner_id": planner["planner_id"],
            "production_energy_claim_authorized": False,
        },
        "checks": {
            "latest_pose_and_ground_plane_valid": True,
            "all_pose_and_ground_plane_evidence_valid": True,
            "safety_envelope_qualified": True,
            "motion_profile_qualified": True,
            "all_traversable_surface_masks_valid": True,
            "traversable_surface_evidence_qualified": True,
            "perception_frozen_test_qualified": True,
            "s100p_qwen_board_acceptance_qualified": True,
            "energy_calibration_qualified": True,
            "paired_route_energy_acceptance_qualified": False,
            "all_planned_targets_reachable": True,
        },
        "energy_calibration": {"sha256": "e" * 64},
        "board_acceptance": {"sha256": "b" * 64},
        "planner_identity": planner,
        "artifacts": {
            "plan": {"path": str(plan_path), "sha256": plan_sha},
            "mcu": {"binary_file": str(mcu_path), "binary_sha256": mcu_sha},
        },
    }
    run_report["run_content_id"] = canonical_sha256(run_report)
    run_path = tmp_path / "run-report.json"
    run_sha = _write_json(run_path, run_report)
    ack_path = tmp_path / "acks.bin"
    ack_path.write_bytes(ack_log())
    odometry_path = tmp_path / "odometry.json"
    _write_json(odometry_path, odometry())
    bms_path = tmp_path / "bms.json"
    bms_sha = _write_json(bms_path, bms())
    output = tmp_path / "execution-receipt.json"
    monkeypatch.setattr(sys, "argv", [
        "build_trial_execution_receipt.py",
        "--sequence-run-report", str(run_path),
        "--trial-id", trial_id,
        "--ack-log", str(ack_path),
        "--odometry", str(odometry_path),
        "--bms-log", str(bms_path),
        "--output", str(output),
    ])
    with pytest.raises(SystemExit) as stopped:
        build_receipt()
    assert stopped.value.code == 0
    receipt_sha = hashlib.sha256(output.read_bytes()).hexdigest()
    evidence = validate_execution_receipt(
        {"path": str(output), "sha256": receipt_sha},
        expected_trial_id=trial_id,
        sequence_run_report_sha256=run_sha,
        bms_log_sha256=bms_sha,
    )
    assert evidence["execution"]["acknowledgements"] == 5
    changed = json.loads(odometry_path.read_text(encoding="utf-8"))
    changed["samples"][5]["y_m"] = 1.0
    odometry_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="odometry source is missing or changed"):
        validate_execution_receipt(
            {"path": str(output), "sha256": receipt_sha},
            expected_trial_id=trial_id,
            sequence_run_report_sha256=run_sha,
            bms_log_sha256=bms_sha,
        )
