from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.mapping import SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.safety import SpatialSafetyEnvelope
from sanitation_vision.speed_calibration import validate_target_motion_profile
from sanitation_vision.deployment_evidence import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a route against an independent truth occupancy/litter grid")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--truth-grid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--obstacle-probability", type=float, default=0.62)
    parser.add_argument("--vehicle-radius", type=float, default=0.35)
    parser.add_argument("--safety-margin", type=float, default=0.25)
    parser.add_argument("--perception-mapping-error", type=float, default=0.0)
    parser.add_argument("--vehicle-localization-error", type=float, default=0.0)
    parser.add_argument("--control-tracking-error", type=float, default=0.0)
    parser.add_argument("--dynamic-motion-allowance", type=float, default=0.0)
    parser.add_argument(
        "--safety-envelope",
        help="Versioned envelope JSON; overrides the six direct clearance arguments",
    )
    parser.add_argument(
        "--allow-legacy-plan-without-envelope",
        action="store_true",
        help="Software smoke only; strict acceptance requires the plan to declare its generation envelope",
    )
    parser.add_argument(
        "--allow-unqualified-safety-envelope", action="store_true",
        help="Software smoke only; strict target-vehicle acceptance rejects synthetic/development envelopes",
    )
    parser.add_argument("--cleaning-radius", type=float, default=0.35)
    parser.add_argument("--litter-threshold", type=float, default=0.40)
    parser.add_argument("--minimum-litter-observations", type=int, default=1)
    parser.add_argument("--maximum-speed", type=float, default=1.20)
    parser.add_argument("--verified-cautious-deceleration", type=float, default=0.80)
    parser.add_argument("--verified-speed-command-latency", type=float, default=0.15)
    parser.add_argument(
        "--motion-profile-limits",
        help="Qualified sanitation-motion-profile-calibration/2 target-vehicle report",
    )
    parser.add_argument(
        "--allow-unqualified-motion-profile", action="store_true",
        help="Software smoke only; use direct placeholder deceleration/latency values",
    )
    parser.add_argument(
        "--allow-legacy-speed-profile", action="store_true",
        help="Software smoke only; strict acceptance requires braking-preview metadata and commands",
    )
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    truth = SemanticOccupancyGrid.load(args.truth_grid)
    if args.motion_profile_limits:
        motion_path = Path(args.motion_profile_limits).resolve()
        motion_report = json.loads(motion_path.read_text(encoding="utf-8"))
        validated_motion = validate_target_motion_profile(
            motion_report, report_path=motion_path,
        )
        verified_deceleration = float(validated_motion["planner_limits"]["cautious_deceleration_mps2"])
        verified_latency = float(validated_motion["planner_limits"]["speed_command_latency_s"])
        verified_cleaning_speed = float(validated_motion["planner_limits"]["cleaning_speed_mps"])
        required_motion_provenance = {
            "schema": validated_motion["schema"],
            "evidence_scope": "target_vehicle",
            "qualified": True,
            "report_path": str(motion_path),
            "report_sha256": sha256_file(motion_path),
            "report_id": validated_motion["report_id"],
            "input_sha256": validated_motion["input"]["sha256"],
        }
    else:
        verified_deceleration = args.verified_cautious_deceleration
        verified_latency = args.verified_speed_command_latency
        verified_cleaning_speed = None
        required_motion_provenance = None
    envelope = SpatialSafetyEnvelope.load(args.safety_envelope) if args.safety_envelope else SpatialSafetyEnvelope(
        vehicle_radius_m=args.vehicle_radius,
        safety_margin_m=args.safety_margin,
        perception_mapping_error_m=args.perception_mapping_error,
        vehicle_localization_error_m=args.vehicle_localization_error,
        control_tracking_error_m=args.control_tracking_error,
        dynamic_motion_allowance_m=args.dynamic_motion_allowance,
        provenance={"source": "evaluate_plan_safety_command_line"},
    )
    report = evaluate_plan(
        plan, truth, obstacle_probability=args.obstacle_probability,
        vehicle_radius_m=envelope.vehicle_radius_m,
        safety_margin_m=envelope.safety_margin_m,
        perception_mapping_error_m=envelope.perception_mapping_error_m,
        vehicle_localization_error_m=envelope.vehicle_localization_error_m,
        control_tracking_error_m=envelope.control_tracking_error_m,
        dynamic_motion_allowance_m=envelope.dynamic_motion_allowance_m,
        cleaning_radius_m=args.cleaning_radius, litter_threshold=args.litter_threshold,
        minimum_litter_observations=args.minimum_litter_observations,
        maximum_speed_mps=args.maximum_speed,
        require_plan_safety_envelope=not args.allow_legacy_plan_without_envelope,
        require_target_vehicle_qualification=not args.allow_unqualified_safety_envelope,
        required_safety_provenance=dict(envelope.provenance),
        require_speed_transition_profile=not args.allow_legacy_speed_profile,
        require_target_vehicle_motion_qualification=not args.allow_unqualified_motion_profile,
        verified_deceleration_mps2=verified_deceleration,
        verified_command_latency_s=verified_latency,
        verified_cleaning_speed_mps=verified_cleaning_speed,
        required_motion_provenance=required_motion_provenance,
    )
    payload = {
        "schema": "sanitation-plan-acceptance/3", "plan": str(Path(args.plan).resolve()),
        "truth_grid": str(Path(args.truth_grid).resolve()), **report,
        "scope": "Use an independently labelled truth grid for acceptance; evaluating on the planner input is only a software smoke test.",
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 2)


if __name__ == "__main__":
    main()
