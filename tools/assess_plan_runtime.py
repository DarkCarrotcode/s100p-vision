from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import SemanticOccupancyGrid
from sanitation_vision.plan_monitor import PlanValidityConfig, assess_plan
from sanitation_vision.planning import RoutePlan
from sanitation_vision.safety import SpatialSafetyEnvelope


def main() -> None:
    parser = argparse.ArgumentParser(description="Revalidate an active route against the latest semantic map")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--pose-x", type=float, required=True)
    parser.add_argument("--pose-y", type=float, required=True)
    parser.add_argument("--pose-yaw", type=float, required=True)
    parser.add_argument("--now-s", type=float, required=True, help="Monotonic timestamp")
    parser.add_argument("--plan-created-s", type=float, required=True)
    parser.add_argument("--last-map-update-s", type=float, required=True)
    parser.add_argument("--reached-target-id", type=int, action="append", default=[])
    parser.add_argument("--maximum-plan-age-s", type=float, default=5.0)
    parser.add_argument("--maximum-map-age-s", type=float, default=0.50)
    parser.add_argument("--maximum-path-deviation-m", type=float, default=0.50)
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
        "--allow-unqualified-safety-envelope", action="store_true",
        help="Software smoke only; never enable on the vehicle",
    )
    parser.add_argument(
        "--allow-unqualified-motion-profile", action="store_true",
        help="Software smoke only; never enable on the vehicle",
    )
    parser.add_argument("--obstacle-probability", type=float, default=0.62)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = RoutePlan.from_dict(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    grid = SemanticOccupancyGrid.load(args.grid)
    envelope = SpatialSafetyEnvelope.load(args.safety_envelope) if args.safety_envelope else SpatialSafetyEnvelope(
        vehicle_radius_m=args.vehicle_radius,
        safety_margin_m=args.safety_margin,
        perception_mapping_error_m=args.perception_mapping_error,
        vehicle_localization_error_m=args.vehicle_localization_error,
        control_tracking_error_m=args.control_tracking_error,
        dynamic_motion_allowance_m=args.dynamic_motion_allowance,
        provenance={"source": "assess_plan_runtime_command_line"},
    )
    if args.safety_envelope and not envelope.qualified_for_target_vehicle and not args.allow_unqualified_safety_envelope:
        raise ValueError(
            "safety envelope is not qualified for the target vehicle; "
            "use --allow-unqualified-safety-envelope only for software smoke tests"
        )
    assessment = assess_plan(
        plan,
        grid,
        Pose2D(args.pose_x, args.pose_y, args.pose_yaw),
        now_s=args.now_s,
        plan_created_s=args.plan_created_s,
        last_map_update_s=args.last_map_update_s,
        reached_target_ids=args.reached_target_id,
        config=PlanValidityConfig(
            obstacle_probability=args.obstacle_probability,
            vehicle_radius_m=envelope.vehicle_radius_m,
            safety_margin_m=envelope.safety_margin_m,
            perception_mapping_error_m=envelope.perception_mapping_error_m,
            vehicle_localization_error_m=envelope.vehicle_localization_error_m,
            control_tracking_error_m=envelope.control_tracking_error_m,
            dynamic_motion_allowance_m=envelope.dynamic_motion_allowance_m,
            safety_provenance=envelope.provenance,
            require_target_vehicle_qualification=not args.allow_unqualified_safety_envelope,
            require_target_vehicle_motion_qualification=not args.allow_unqualified_motion_profile,
            maximum_plan_age_s=args.maximum_plan_age_s,
            maximum_map_age_s=args.maximum_map_age_s,
            maximum_path_deviation_m=args.maximum_path_deviation_m,
        ),
    )
    payload = assessment.to_dict()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if assessment.valid else 2)


if __name__ == "__main__":
    main()
