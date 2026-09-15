from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sanitation_vision.route_trial_analysis import analyze_paired_route_trials
from sanitation_vision.cleaning_outcome import validate_cleaning_outcome
from sanitation_vision.energy_calibration import integrate_energy_wh
from sanitation_vision.energy_evidence import (
    ROUTE_ENERGY_LIMITS,
    validate_planner_identity,
    validate_supervised_trial_run_report,
    validate_target_energy_calibration,
)
from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.trial_execution import validate_execution_receipt
from tools.prepare_vehicle_video import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze paired baseline/candidate sweeper route trials")
    parser.add_argument("--trials", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--evidence-scope", choices=("development", "target_vehicle"), default="development")
    parser.add_argument("--energy-calibration")
    parser.add_argument("--board-acceptance")
    parser.add_argument("--minimum-pairs", type=int, default=10)
    parser.add_argument("--minimum-energy-reduction", type=float, default=0.05)
    parser.add_argument("--maximum-time-increase", type=float, default=0.0)
    parser.add_argument("--minimum-litter-coverage", type=float, default=0.95)
    parser.add_argument("--maximum-coverage-drop", type=float, default=0.01)
    parser.add_argument("--minimum-order-fraction", type=float, default=0.40)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.evidence_scope == "target_vehicle" and (
        args.minimum_pairs < ROUTE_ENERGY_LIMITS["minimum_pairs"]
        or args.minimum_energy_reduction < ROUTE_ENERGY_LIMITS["minimum_energy_reduction"]
        or args.maximum_time_increase > ROUTE_ENERGY_LIMITS["maximum_time_increase"]
        or args.minimum_litter_coverage < ROUTE_ENERGY_LIMITS["minimum_litter_coverage"]
        or args.maximum_coverage_drop > ROUTE_ENERGY_LIMITS["maximum_coverage_drop"]
        or args.minimum_order_fraction < ROUTE_ENERGY_LIMITS["minimum_order_fraction"]
        or args.bootstrap_repetitions < ROUTE_ENERGY_LIMITS["minimum_bootstrap_repetitions"]
    ):
        raise ValueError("target paired-route gates may not weaken production limits")
    input_path = Path(args.trials).resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    pairs = payload.get("pairs", payload) if isinstance(payload, dict) else payload
    support = {}
    energy_reference = None
    board_reference = None
    raw_bms_logs = []
    raw_safety_logs = []
    supervised_run_reports = []
    execution_receipts = []
    cleaning_outcomes = []
    observed_cleaning_materials: set[str] = set()
    observed_cleaning_surface_conditions: set[str] = set()
    planner_identity = None
    if args.evidence_scope == "target_vehicle":
        if not isinstance(payload, dict) or payload.get("evidence_scope") != "target_vehicle":
            raise ValueError("target paired-route input must declare evidence_scope=target_vehicle")
        if not args.energy_calibration or not args.board_acceptance:
            raise ValueError("target paired-route acceptance requires energy calibration and board acceptance")
        if not isinstance(pairs, list):
            raise ValueError("paired-route input must contain a pairs list")
        for row in pairs:
            if not isinstance(row, dict) or not all(
                isinstance(row.get(name), str) and row[name].strip()
                for name in ("session_id", "route_id", "capture_group_id")
            ):
                raise ValueError("every target route pair requires session_id, route_id and capture_group_id")
        support = {
            "sessions": len({row["session_id"] for row in pairs}),
            "routes": len({row["route_id"] for row in pairs}),
            "capture_groups": len({row["capture_group_id"] for row in pairs}),
        }
        energy_path = Path(args.energy_calibration).resolve()
        energy_payload = json.loads(energy_path.read_text(encoding="utf-8"))
        validate_target_energy_calibration(energy_payload, report_path=energy_path)
        board_path = Path(args.board_acceptance).resolve()
        board_payload = json.loads(board_path.read_text(encoding="utf-8"))
        if not (
            isinstance(board_payload, dict)
            and board_payload.get("schema") == "sanitation-s100p-acceptance/7"
            and board_payload.get("evidence_scope") == "target_vehicle"
            and board_payload.get("passed") is True
        ):
            raise ValueError("route trials require a passed target S100P/Qwen board acceptance")
        energy_reference = {"path": str(energy_path), "sha256": sha256_file(energy_path)}
        board_reference = {"path": str(board_path), "sha256": sha256_file(board_path)}
        deployment_reference = board_payload.get("deployment_manifest")
        if not isinstance(deployment_reference, dict) or not isinstance(deployment_reference.get("sha256"), str):
            raise ValueError("board acceptance lacks deployment manifest provenance")
        normalized_pairs = []
        seen_bms_logs = set()
        seen_safety_logs = set()
        seen_run_reports = set()
        seen_execution_receipts = set()
        seen_cleaning_outcomes = set()
        for pair in pairs:
            normalized_pair = {**pair}
            layout_id = pair.get("layout_id")
            if not isinstance(layout_id, str) or not layout_id.strip():
                raise ValueError("every target route pair requires a shared layout_id")
            pair_camera_pose_id = None
            for side in ("baseline", "candidate"):
                run = pair.get(side)
                if not isinstance(run, dict):
                    raise ValueError(f"route pair lacks {side} run")
                if run.get("deployment_manifest_sha256") != deployment_reference["sha256"]:
                    raise ValueError("every route run must use the board-accepted deployment manifest")
                trial_id = run.get("supervised_trial_id")
                if not isinstance(trial_id, str) or not trial_id.strip():
                    raise ValueError("every target route run requires supervised_trial_id")
                run_evidence = validate_supervised_trial_run_report(
                    run.get("sequence_run_report"),
                    expected_trial_id=trial_id,
                    energy_calibration_sha256=energy_reference["sha256"],
                    board_acceptance_sha256=board_reference["sha256"],
                )
                report_key = (run_evidence["path"], run_evidence["sha256"])
                if report_key in seen_run_reports:
                    raise ValueError("every target route run requires a distinct sequence run report")
                seen_run_reports.add(report_key)
                supervised_run_reports.append({
                    "path": run_evidence["path"],
                    "sha256": run_evidence["sha256"],
                    "run_content_id": run_evidence["run_content_id"],
                    "trial_id": trial_id,
                })
                for key, collection in (("bms_log", raw_bms_logs), ("safety_log", raw_safety_logs)):
                    reference = run.get(key)
                    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str) or not isinstance(reference.get("sha256"), str):
                        raise ValueError(f"every target route run requires a hash-bound {key}")
                    log_path = Path(reference["path"]).resolve()
                    if not log_path.is_file() or sha256_file(log_path) != reference["sha256"]:
                        raise ValueError(f"target route raw log is missing or changed: {log_path}")
                    collection.append({"path": str(log_path), "sha256": reference["sha256"]})
                bms_key = (raw_bms_logs[-1]["path"], raw_bms_logs[-1]["sha256"])
                safety_key = (raw_safety_logs[-1]["path"], raw_safety_logs[-1]["sha256"])
                if bms_key in seen_bms_logs or safety_key in seen_safety_logs:
                    raise ValueError("every target route run requires distinct raw BMS and safety logs")
                seen_bms_logs.add(bms_key)
                seen_safety_logs.add(safety_key)
                bms_payload = json.loads(Path(raw_bms_logs[-1]["path"]).read_text(encoding="utf-8"))
                samples = bms_payload.get("samples") if isinstance(bms_payload, dict) else bms_payload
                if not isinstance(samples, list) or len(samples) < 2:
                    raise ValueError("target route BMS log contains too few samples")
                safety_payload = json.loads(Path(raw_safety_logs[-1]["path"]).read_text(encoding="utf-8"))
                safety_qualification = safety_payload.get("safety_qualification") if isinstance(safety_payload, dict) else None
                speed_transition = safety_payload.get("speed_transition") if isinstance(safety_payload, dict) else None
                if not (
                    isinstance(safety_payload, dict)
                    and safety_payload.get("schema") == "sanitation-plan-acceptance/3"
                    and safety_payload.get("passed") is True
                    and isinstance(safety_qualification, dict)
                    and safety_qualification.get("required_for_this_run") is True
                    and safety_qualification.get("required_envelope_qualified_for_target_vehicle") is True
                    and safety_qualification.get("plan_envelope_qualified_for_target_vehicle") is True
                    and isinstance(speed_transition, dict)
                    and speed_transition.get("qualified_for_target_vehicle") is True
                ):
                    raise ValueError("target route requires a passed target-qualified plan safety /3 log")
                normalized_run = {**run, "samples": samples, "safety_passed": True}
                normalized_run.pop("energy_wh", None)
                normalized_pair[side] = normalized_run
                receipt = validate_execution_receipt(
                    run.get("execution_receipt"),
                    expected_trial_id=trial_id,
                    sequence_run_report_sha256=run_evidence["sha256"],
                    bms_log_sha256=raw_bms_logs[-1]["sha256"],
                )
                receipt_key = (receipt["path"], receipt["sha256"])
                if receipt_key in seen_execution_receipts:
                    raise ValueError("every target route run requires a distinct execution receipt")
                seen_execution_receipts.add(receipt_key)
                measured_energy = integrate_energy_wh(samples)
                if not math.isclose(
                    receipt["energy_wh"], measured_energy, rel_tol=1e-9, abs_tol=1e-9
                ):
                    raise ValueError("execution receipt energy differs from route BMS log")
                execution_receipts.append({
                    "path": receipt["path"],
                    "sha256": receipt["sha256"],
                    "receipt_id": receipt["receipt_id"],
                    "trial_id": trial_id,
                })
                outcome = validate_cleaning_outcome(
                    run.get("cleaning_outcome"),
                    expected_trial_id=trial_id,
                    expected_layout_id=layout_id,
                )
                outcome_key = (outcome["path"], outcome["sha256"])
                if outcome_key in seen_cleaning_outcomes:
                    raise ValueError("every target route run requires a distinct cleaning outcome")
                seen_cleaning_outcomes.add(outcome_key)
                if pair_camera_pose_id is None:
                    pair_camera_pose_id = outcome["camera_pose_id"]
                elif outcome["camera_pose_id"] != pair_camera_pose_id:
                    raise ValueError("paired cleaning outcomes must use the same camera_pose_id")
                observed_cleaning_materials.update(outcome["materials"])
                observed_cleaning_surface_conditions.add(outcome["surface_condition"])
                cleaning_outcomes.append({
                    "path": outcome["path"],
                    "sha256": outcome["sha256"],
                    "receipt_id": outcome["receipt_id"],
                    "trial_id": trial_id,
                    "layout_id": outcome["layout_id"],
                    "camera_pose_id": outcome["camera_pose_id"],
                    "materials": outcome["materials"],
                    "surface_condition": outcome["surface_condition"],
                })
                normalized_run["duration_s"] = receipt["execution"]["duration_s"]
                normalized_run["path_length_m"] = receipt["trajectory"][
                    "actual_odometry_distance_m"
                ]
                normalized_run["litter_coverage"] = outcome["litter_coverage"]
            candidate = pair["candidate"]
            if candidate.get("energy_calibration_sha256") != energy_reference["sha256"]:
                raise ValueError("every candidate run must use the accepted energy calibration")
            if candidate.get("planner_energy_coefficients") != energy_payload.get("coefficients"):
                raise ValueError("candidate run planner coefficients differ from energy calibration")
            candidate_planner = validate_planner_identity(candidate.get("planner_identity"))
            if candidate_planner["planner_id"] != run_evidence["planner_identity"]["planner_id"]:
                raise ValueError("candidate planner identity differs from its sequence run report")
            if any(
                candidate_planner["planner_config"].get(name) != value
                for name, value in energy_payload["coefficients"].items()
            ):
                raise ValueError("candidate planner identity differs from energy coefficients")
            if planner_identity is None:
                planner_identity = candidate_planner
            elif candidate_planner["planner_id"] != planner_identity["planner_id"]:
                raise ValueError("all candidate runs must use the same planner identity")
            normalized_pairs.append(normalized_pair)
        pairs = normalized_pairs
        support["cleaning_materials"] = len(observed_cleaning_materials)
        support["cleaning_surface_conditions"] = len(
            observed_cleaning_surface_conditions
        )
    result = analyze_paired_route_trials(
        pairs,
        minimum_pairs=args.minimum_pairs,
        minimum_energy_reduction=args.minimum_energy_reduction,
        maximum_time_increase=args.maximum_time_increase,
        minimum_litter_coverage=args.minimum_litter_coverage,
        maximum_coverage_drop=args.maximum_coverage_drop,
        minimum_order_fraction=args.minimum_order_fraction,
        bootstrap_repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    result["schema"] = "sanitation-paired-route-trials/2"
    result["profile"] = "acceptance"
    result["evidence_scope"] = args.evidence_scope
    result["input"] = {"path": str(input_path), "sha256": sha256_file(input_path)}
    result["support"] = support
    result["cleaning_strata"] = {
        "materials": sorted(observed_cleaning_materials),
        "surface_conditions": sorted(observed_cleaning_surface_conditions),
    }
    result["analysis"] = {
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "seed": args.seed,
    }
    result["gates"] = {
        **ROUTE_ENERGY_LIMITS,
        "minimum_pairs": args.minimum_pairs,
        "minimum_energy_reduction": args.minimum_energy_reduction,
        "maximum_time_increase": args.maximum_time_increase,
        "minimum_litter_coverage": args.minimum_litter_coverage,
        "maximum_coverage_drop": args.maximum_coverage_drop,
        "minimum_order_fraction": args.minimum_order_fraction,
    }
    target_checks = {
        "target_vehicle_evidence": args.evidence_scope == "target_vehicle",
        "minimum_sessions": bool(support) and support["sessions"] >= ROUTE_ENERGY_LIMITS["minimum_sessions"],
        "minimum_routes": bool(support) and support["routes"] >= ROUTE_ENERGY_LIMITS["minimum_routes"],
        "minimum_capture_groups": bool(support) and support["capture_groups"] >= ROUTE_ENERGY_LIMITS["minimum_capture_groups"],
        "minimum_cleaning_materials": bool(support) and support["cleaning_materials"] >= ROUTE_ENERGY_LIMITS["minimum_cleaning_materials"],
        "minimum_cleaning_surface_conditions": bool(support) and support["cleaning_surface_conditions"] >= ROUTE_ENERGY_LIMITS["minimum_cleaning_surface_conditions"],
        "source_bound_to_energy_calibration": energy_reference is not None,
        "source_bound_to_board_acceptance": board_reference is not None,
        "all_candidate_runs_bound_to_calibration": energy_reference is not None,
        "all_runs_bound_to_deployment": board_reference is not None,
        "raw_bms_logs_verified": bool(raw_bms_logs),
        "raw_safety_logs_verified": bool(raw_safety_logs),
        "supervised_sequence_runs_verified": bool(supervised_run_reports),
        "completed_execution_receipts_verified": bool(execution_receipts),
        "independent_cleaning_outcomes_verified": bool(cleaning_outcomes),
        "candidate_planner_identity_consistent": planner_identity is not None,
    }
    result["checks"].update(target_checks)
    result["bound_evidence"] = {
        "energy_calibration": energy_reference,
        "board_acceptance": board_reference,
    }
    result["raw_logs"] = {
        "bms": raw_bms_logs,
        "safety": raw_safety_logs,
        "sequence_runs": supervised_run_reports,
        "execution_receipts": execution_receipts,
        "cleaning_outcomes": cleaning_outcomes,
    }
    result["planner_identity"] = planner_identity
    result["qualified_for_target_vehicle"] = bool(result["qualified"] and all(target_checks.values()))
    result["acceptance_id"] = canonical_sha256({key: value for key, value in result.items() if key != "acceptance_id"})
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError(f"refusing to overwrite existing paired-route report: {output}")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if (result["qualified_for_target_vehicle"] if args.evidence_scope == "target_vehicle" else result["qualified"]) else 2)


if __name__ == "__main__":
    main()
