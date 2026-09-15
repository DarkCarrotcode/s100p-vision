from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

from sanitation_vision.cleaning_outcome import (
    CLEANING_OUTCOME_SCHEMA,
    analyze_cleaning_outcome,
)
from sanitation_vision.energy_evidence import (
    build_planner_identity,
    validate_target_energy_calibration,
    validate_target_route_energy_acceptance,
)
from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.mcu import encode_ack
from sanitation_vision.planning import PlannerConfig
from sanitation_vision.trial_execution import (
    EXECUTION_RECEIPT_SCHEMA,
    analyze_supervised_trial_execution,
)
from tools.analyze_route_trials import main as analyze_routes
from tools.calibrate_energy_model import main as calibrate


TRUE = {
    "drive_energy_wh_per_m": 0.42,
    "turn_energy_wh_per_rad": 0.16,
    "idle_power_w": 32.0,
    "cleaner_power_w": 145.0,
}


def write_json(path: Path, value) -> str:
    path.write_text(json.dumps(value), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def energy_wh(distance: float, turn_deg: float, duration: float, cleaning: float) -> float:
    return (
        TRUE["drive_energy_wh_per_m"] * distance
        + TRUE["turn_energy_wh_per_rad"] * abs(turn_deg) * 3.141592653589793 / 180.0
        + TRUE["idle_power_w"] * duration / 3600.0
        + TRUE["cleaner_power_w"] * cleaning / 3600.0
    )


def trial(
    root: Path,
    identifier: str,
    distance: float,
    turn: float,
    duration: float,
    cleaning: float,
    session: str,
    group: str,
) -> dict:
    consumed = energy_wh(distance, turn, duration, cleaning)
    log = root / f"{identifier}-bms.json"
    digest = write_json(log, {
        "samples": [
            {"timestamp_s": 0.0, "power_w": consumed * 3600.0 / duration},
            {"timestamp_s": duration, "power_w": consumed * 3600.0 / duration},
        ]
    })
    return {
        "trial_id": identifier,
        "distance_m": distance,
        "turn_deg": turn,
        "duration_s": duration,
        "cleaning_duration_s": cleaning,
        "session_id": session,
        "capture_group_id": group,
        "bms_log": {"path": str(log), "sha256": digest},
    }


def build_energy_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    calibration_specs = [
        (0, 0, 30, 0), (0, 0, 60, 0), (10, 0, 12, 0), (20, 0, 22, 0),
        (0, 90, 4, 0), (0, 180, 7, 0), (0, 0, 20, 20), (5, 45, 15, 8),
    ]
    validation_specs = [(8, 30, 14, 4), (15, 120, 24, 10), (2, 270, 12, 0), (0, 0, 45, 25)]
    calibration = [
        trial(tmp_path, f"c{i}", *spec, f"cal-session-{i % 2}", f"cal-group-{i % 4}")
        for i, spec in enumerate(calibration_specs)
    ]
    validation = [
        trial(tmp_path, f"v{i}", *spec, "val-session-0", f"val-group-{i % 2}")
        for i, spec in enumerate(validation_specs)
    ]
    fingerprint = "a" * 64
    calibration_input = tmp_path / "calibration.json"
    validation_input = tmp_path / "validation.json"
    write_json(calibration_input, {
        "evidence_scope": "target_vehicle",
        "dataset_fingerprint_sha256": fingerprint,
        "trials": calibration,
    })
    write_json(validation_input, {
        "evidence_scope": "target_vehicle",
        "dataset_fingerprint_sha256": fingerprint,
        "trials": validation,
    })
    output = tmp_path / "energy-report.json"
    monkeypatch.setattr(sys, "argv", [
        "calibrate_energy_model.py",
        "--calibration", str(calibration_input),
        "--validation", str(validation_input),
        "--output", str(output),
        "--evidence-scope", "target_vehicle",
    ])
    with pytest.raises(SystemExit) as stopped:
        calibrate()
    assert stopped.value.code == 0
    return output


def build_cleaning_outcome_fixture(
    root: Path, trial_id: str, layout_id: str, surface_condition: str
) -> dict[str, str]:
    before_image = root / f"{trial_id}-before.png"
    after_image = root / f"{trial_id}-after.png"
    color = int(hashlib.sha256(trial_id.encode("utf-8")).hexdigest()[:2], 16)
    Image.new("RGB", (200, 200), (color, 30, 30)).save(before_image)
    Image.new("RGB", (200, 200), ((color + 1) % 256, 30, 30)).save(after_image)
    annotations = []
    for index in range(10):
        x = 5 + (index % 5) * 30
        y = 5 + (index // 5) * 30
        annotations.append({
            "id": index + 1,
            "image_id": 1,
            "category_id": 1,
            "iscrowd": 0,
            "attributes": {
                "material": ("cigarette_butt", "paper", "plastic")[index % 3]
            },
            "segmentation": [[x, y, x + 8, y, x + 8, y + 8, x, y + 8]],
        })
    base = {
        "images": [{"id": 1, "file_name": "audit.png", "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "litter"}],
    }
    before_coco = root / f"{trial_id}-before-coco.json"
    after_coco = root / f"{trial_id}-after-coco.json"
    write_json(before_coco, {**base, "annotations": annotations})
    write_json(after_coco, {**base, "annotations": []})
    metadata_path = root / f"{trial_id}-cleaning-metadata.json"
    metadata = {
        "schema": "sanitation-cleaning-audit-metadata/1",
        "trial_id": trial_id,
        "layout_id": layout_id,
        "camera_pose_id": "fixed-audit-camera-01",
        "surface_condition": surface_condition,
        "trial_operator_name": "vehicle-test-operator",
        "reviewer_name": "independent-reviewer",
        "reviewed_at": "2026-04-03T10:00:00+08:00",
        "before_captured_at": "2026-04-03T09:00:00+08:00",
        "after_captured_at": "2026-04-03T09:10:00+08:00",
        "independent_reviewer": True,
        "fixed_scene_no_new_litter": True,
    }
    write_json(metadata_path, metadata)
    analysis = analyze_cleaning_outcome(
        before_image, before_coco, after_image, after_coco, metadata
    )
    paths = {
        "before_image": before_image,
        "before_coco": before_coco,
        "after_image": after_image,
        "after_coco": after_coco,
        "metadata": metadata_path,
    }
    outcome = {
        "schema": CLEANING_OUTCOME_SCHEMA,
        "evidence_scope": "target_vehicle",
        **analysis,
        "inputs": {
            name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, path in paths.items()
        },
    }
    outcome["receipt_id"] = canonical_sha256(outcome)
    outcome_path = root / f"{trial_id}-cleaning-outcome.json"
    outcome_sha = write_json(outcome_path, outcome)
    return {"path": str(outcome_path), "sha256": outcome_sha}


def test_target_energy_tool_produces_valid_immutable_measured_coefficients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = build_energy_report(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    evidence = validate_target_energy_calibration(payload, report_path=report)
    assert evidence["coefficients"] == pytest.approx(TRUE)
    monkeypatch.setattr(sys, "argv", [
        "calibrate_energy_model.py",
        "--calibration", payload["inputs"]["calibration"]["path"],
        "--validation", payload["inputs"]["validation"]["path"],
        "--output", str(report),
        "--evidence-scope", "target_vehicle",
    ])
    with pytest.raises(ValueError, match="refusing to overwrite"):
        calibrate()


def test_target_energy_report_rejects_changed_raw_bms_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = build_energy_report(tmp_path, monkeypatch)
    payload = json.loads(report.read_text(encoding="utf-8"))
    Path(payload["raw_bms_logs"][0]["path"]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="raw BMS log"):
        validate_target_energy_calibration(payload, report_path=report)


def test_paired_routes_bind_raw_logs_calibration_board_and_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    energy_report = build_energy_report(tmp_path, monkeypatch)
    energy_payload = json.loads(energy_report.read_text(encoding="utf-8"))
    energy_sha = hashlib.sha256(energy_report.read_bytes()).hexdigest()
    planner_identity = build_planner_identity(
        PlannerConfig(**energy_payload["coefficients"])
    )
    deployment = tmp_path / "deployment.json"
    deployment_sha = write_json(deployment, {"manifest": "exact-S100P-bundle"})
    board = tmp_path / "board.json"
    write_json(board, {
        "schema": "sanitation-s100p-acceptance/7",
        "evidence_scope": "target_vehicle",
        "passed": True,
        "deployment_manifest": {"path": str(deployment), "sha256": deployment_sha},
    })
    pairs = []
    for index in range(10):
        layout_id = f"layout-{index}"
        surface_condition = "dry_asphalt" if index % 2 == 0 else "wet_asphalt"
        runs = {}
        for side, duration, power in (("baseline", 100.0, 3600.0), ("candidate", 90.0, 3600.0)):
            distance = 80.0 if side == "baseline" else 72.0
            bms = tmp_path / f"route-{index}-{side}-bms.json"
            safety = tmp_path / f"route-{index}-{side}-safety.json"
            bms_payload = {
                "clock_id": "vehicle-monotonic-1",
                "samples": [
                    {"timestamp_s": step * 0.5, "power_w": power}
                    for step in range(int(duration / 0.5) + 1)
                ],
            }
            bms_sha = write_json(bms, bms_payload)
            safety_sha = write_json(safety, {
                "schema": "sanitation-plan-acceptance/3",
                "passed": True,
                "safety_qualification": {
                    "required_for_this_run": True,
                    "required_envelope_qualified_for_target_vehicle": True,
                    "plan_envelope_qualified_for_target_vehicle": True,
                },
                "speed_transition": {"qualified_for_target_vehicle": True},
            })
            trial_id = f"pair-{index}-{side}"
            plan_id = hashlib.sha256(trial_id.encode("utf-8")).hexdigest()[:16]
            plan = tmp_path / f"{trial_id}-plan.json"
            mcu = tmp_path / f"{trial_id}-mcu.bin"
            plan_payload = {
                "protocol_version": "sanitation-mcu/1",
                "plan_id": plan_id,
                "start": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "safety_envelope": {
                    "control_tracking_error_m": 0.15,
                    "vehicle_localization_error_m": 0.05,
                },
                "legs": [{
                    "target": {"target_id": 1},
                    "waypoints_xy_m": [[0.0, 0.0], [distance, 0.0]],
                }],
                "commands": [
                    {
                        "id": 0, "action": "drive", "distance_m": distance,
                        "speed_mps": distance / duration, "cleaning": True,
                        "requires_ack": True,
                    },
                    {"id": 1, "action": "stop", "requires_ack": True},
                ],
            }
            plan_sha = write_json(plan, plan_payload)
            mcu.write_bytes(f"mcu-{trial_id}".encode("utf-8"))
            mcu_sha = hashlib.sha256(mcu.read_bytes()).hexdigest()
            sequence_report = {
                "schema": "sanitation-recorded-route-run/1",
                "evidence_scope": "supervised_trial",
                "supervised_trial_motion_authorized": True,
                "target_vehicle_motion_authorized": False,
                "supervised_trial": {
                    "trial_id": trial_id,
                    "planner_id": planner_identity["planner_id"],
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
                "energy_calibration": {"sha256": energy_sha},
                "board_acceptance": {
                    "sha256": hashlib.sha256(board.read_bytes()).hexdigest()
                },
                "planner_identity": planner_identity,
                "artifacts": {
                    "plan": {"path": str(plan), "sha256": plan_sha},
                    "mcu": {"binary_file": str(mcu), "binary_sha256": mcu_sha},
                },
            }
            sequence_report["run_content_id"] = canonical_sha256(sequence_report)
            sequence_report_path = tmp_path / f"{trial_id}-run-report.json"
            sequence_report_sha = write_json(sequence_report_path, sequence_report)
            ack = tmp_path / f"{trial_id}-acks.bin"
            ack.write_bytes(
                encode_ack(plan_id, 0, "drive", cleaning=True)
                + encode_ack(plan_id, 1, "stop")
            )
            ack_sha = hashlib.sha256(ack.read_bytes()).hexdigest()
            odometry = tmp_path / f"{trial_id}-odometry.json"
            odometry_payload = {
                "clock_id": "vehicle-monotonic-1",
                "samples": [
                    {
                        "timestamp_s": step * 0.2,
                        "x_m": distance * (step * 0.2) / duration,
                        "y_m": 0.0,
                        "yaw_deg": 0.0,
                    }
                    for step in range(int(duration / 0.2) + 1)
                ],
            }
            odometry_sha = write_json(odometry, odometry_payload)
            execution = analyze_supervised_trial_execution(
                plan_payload,
                ack.read_bytes(),
                odometry_payload,
                bms_payload,
            )
            assert execution["qualified"]
            receipt_payload = {
                "schema": EXECUTION_RECEIPT_SCHEMA,
                "evidence_scope": "supervised_trial",
                "trial_id": trial_id,
                "sequence_run_content_id": sequence_report["run_content_id"],
                "planner_id": planner_identity["planner_id"],
                **execution,
                "inputs": {
                    "sequence_run_report": {
                        "path": str(sequence_report_path),
                        "sha256": sequence_report_sha,
                    },
                    "plan": {"path": str(plan), "sha256": plan_sha},
                    "ack_log": {"path": str(ack), "sha256": ack_sha},
                    "odometry": {"path": str(odometry), "sha256": odometry_sha},
                    "bms_log": {"path": str(bms), "sha256": bms_sha},
                },
            }
            receipt_payload["receipt_id"] = canonical_sha256(receipt_payload)
            receipt = tmp_path / f"{trial_id}-execution-receipt.json"
            receipt_sha = write_json(receipt, receipt_payload)
            cleaning_outcome = build_cleaning_outcome_fixture(
                tmp_path, trial_id, layout_id, surface_condition
            )
            runs[side] = {
                # These legacy summary fields are intentionally false. route
                # acceptance must derive the measurements from hash-bound evidence.
                "duration_s": 1.0,
                "path_length_m": 0.1,
                "litter_coverage": 0.0,
                "deployment_manifest_sha256": deployment_sha,
                "bms_log": {"path": str(bms), "sha256": bms_sha},
                "safety_log": {"path": str(safety), "sha256": safety_sha},
                "supervised_trial_id": trial_id,
                "sequence_run_report": {
                    "path": str(sequence_report_path),
                    "sha256": sequence_report_sha,
                },
                "execution_receipt": {
                    "path": str(receipt),
                    "sha256": receipt_sha,
                },
                "cleaning_outcome": cleaning_outcome,
            }
        runs["candidate"]["energy_calibration_sha256"] = energy_sha
        runs["candidate"]["planner_energy_coefficients"] = energy_payload["coefficients"]
        runs["candidate"]["planner_identity"] = planner_identity
        pairs.append({
            "pair_id": f"pair-{index}",
            "layout_id": layout_id,
            "order": "baseline_first" if index % 2 == 0 else "candidate_first",
            "session_id": f"session-{index % 3}",
            "route_id": f"route-{index % 3}",
            "capture_group_id": f"group-{index % 5}",
            **runs,
        })
    source = tmp_path / "route-trials.json"
    write_json(source, {"evidence_scope": "target_vehicle", "pairs": pairs})
    output = tmp_path / "route-acceptance.json"
    monkeypatch.setattr(sys, "argv", [
        "analyze_route_trials.py",
        "--trials", str(source),
        "--output", str(output),
        "--evidence-scope", "target_vehicle",
        "--energy-calibration", str(energy_report),
        "--board-acceptance", str(board),
        "--bootstrap-repetitions", "10000",
    ])
    with pytest.raises(SystemExit) as stopped:
        analyze_routes()
    assert stopped.value.code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    evidence = validate_target_route_energy_acceptance(
        payload,
        report_path=output,
        energy_calibration_sha256=energy_sha,
        board_acceptance_sha256=hashlib.sha256(board.read_bytes()).hexdigest(),
    )
    assert evidence["energy_reduction"]["mean"] == pytest.approx(0.10)
    assert evidence["pairs"] == 10
    assert payload["pair_results"][0]["baseline"]["duration_s"] == pytest.approx(100.0)
    assert payload["pair_results"][0]["candidate"]["duration_s"] == pytest.approx(90.0)
    assert payload["pair_results"][0]["baseline"]["path_length_m"] == pytest.approx(80.0)
    assert payload["pair_results"][0]["candidate"]["path_length_m"] == pytest.approx(72.0)
    assert payload["pair_results"][0]["baseline"]["litter_coverage"] == pytest.approx(1.0)
    assert payload["pair_results"][0]["candidate"]["litter_coverage"] == pytest.approx(1.0)
    wrong_planner = build_planner_identity(
        PlannerConfig(
            **energy_payload["coefficients"],
            time_priority_wh_per_s=0.03,
        )
    )
    with pytest.raises(ValueError, match="different planner"):
        validate_target_route_energy_acceptance(
            payload,
            report_path=output,
            energy_calibration_sha256=energy_sha,
            board_acceptance_sha256=hashlib.sha256(board.read_bytes()).hexdigest(),
            planner_identity=wrong_planner,
        )


def test_sequence_parser_exposes_target_energy_evidence() -> None:
    from sanitation_vision.cli import build_parser, process_sequence

    args = build_parser().parse_args([
        "sequence", "--manifest", "sequence.json", "--camera", "camera.json",
        "--output", "out", "--energy-calibration", "energy.json",
        "--route-energy-acceptance", "routes.json",
    ])
    assert args.energy_calibration == "energy.json"
    assert args.route_energy_acceptance == "routes.json"
    trial = build_parser().parse_args([
        "sequence", "--manifest", "missing.json", "--camera", "missing-camera.json",
        "--output", "out", "--evidence-scope", "supervised_trial",
    ])
    with pytest.raises(ValueError, match="supervised-trial-id"):
        process_sequence(trial)


def test_supervised_trial_refuses_nonempty_evidence_output(tmp_path: Path) -> None:
    from sanitation_vision.cli import build_parser, process_sequence

    output = tmp_path / "existing"
    output.mkdir()
    (output / "old-evidence.json").write_text("{}", encoding="utf-8")
    args = build_parser().parse_args([
        "sequence", "--manifest", "missing.json", "--camera", "missing-camera.json",
        "--output", str(output), "--evidence-scope", "supervised_trial",
        "--supervised-trial-id", "pair-01-candidate",
    ])
    with pytest.raises(ValueError, match="non-empty hardware"):
        process_sequence(args)
