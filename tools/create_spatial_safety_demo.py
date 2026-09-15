from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.safety import SpatialSafetyEnvelope


def planner_config(envelope: SpatialSafetyEnvelope) -> PlannerConfig:
    return PlannerConfig(
        vehicle_radius_m=envelope.vehicle_radius_m,
        safety_margin_m=envelope.safety_margin_m,
        perception_mapping_error_m=envelope.perception_mapping_error_m,
        vehicle_localization_error_m=envelope.vehicle_localization_error_m,
        control_tracking_error_m=envelope.control_tracking_error_m,
        dynamic_motion_allowance_m=envelope.dynamic_motion_allowance_m,
        safety_provenance=envelope.provenance,
        extra_clearance_m=0.20,
        cleaning_radius_m=0.35,
    )


def evaluate(plan, grid, envelope):
    return evaluate_plan(
        plan.to_dict(), grid,
        vehicle_radius_m=envelope.vehicle_radius_m,
        safety_margin_m=envelope.safety_margin_m,
        perception_mapping_error_m=envelope.perception_mapping_error_m,
        vehicle_localization_error_m=envelope.vehicle_localization_error_m,
        control_tracking_error_m=envelope.control_tracking_error_m,
        dynamic_motion_allowance_m=envelope.dynamic_motion_allowance_m,
        require_plan_safety_envelope=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic pass/fail regressions for the spatial safety envelope")
    parser.add_argument("--envelope", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    envelope = SpatialSafetyEnvelope.load(args.envelope)
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite spatial safety demo: {output}")
    output.mkdir(parents=True)
    start = Pose2D(1.0, 0.0, 0.0)

    # Scenario A: an old small margin produces a route that is geometrically
    # valid for its own assumptions but fails the measured dynamic envelope.
    dynamic_grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0, height_m=8.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-4.0,
    ))
    dynamic_grid.update_litter([(10.0, 0.0)], label="litter", score=1.0)
    dynamic_cell = dynamic_grid.world_to_cell(5.0, 0.0)
    dynamic_grid.dynamic_log_odds[dynamic_cell] = 5.0
    low = SpatialSafetyEnvelope(vehicle_radius_m=envelope.vehicle_radius_m, safety_margin_m=envelope.safety_margin_m)
    low_plan = EnergyAwarePlanner(dynamic_grid, planner_config(low)).plan(start)
    measured_plan = EnergyAwarePlanner(dynamic_grid, planner_config(envelope)).plan(start)
    low_report = evaluate(low_plan, dynamic_grid, envelope)
    measured_report = evaluate(measured_plan, dynamic_grid, envelope)
    dynamic_grid.save(output / "dynamic_truth_grid.npz")
    dynamic_grid.render(output / "dynamic_truth_grid.png")
    for name, planner_envelope, plan in (
        ("under_budget", low, low_plan), ("measured_budget", envelope, measured_plan),
    ):
        (output / f"{name}_plan.json").write_text(
            json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        EnergyAwarePlanner(dynamic_grid, planner_config(planner_envelope)).render_plan(
            plan, output / f"{name}_route.png", scale=2
        )

    # Scenario B: applying the moving-object allowance to static walls makes a
    # serviceable corridor disappear. Separate layers retain the safe route.
    corridor = SemanticOccupancyGrid(GridConfig(
        width_m=12.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-2.0,
    ))
    corridor.update_litter([(10.0, 0.0)], label="litter", score=1.0)
    for x_index in range(121):
        for y in (-1.2, 1.2):
            cell = corridor.world_to_cell(x_index * 0.1, y)
            if cell is not None:
                corridor.static_log_odds[cell] = 5.0
    split_plan = EnergyAwarePlanner(corridor, planner_config(envelope)).plan(start)
    split_report = evaluate(split_plan, corridor, envelope)
    uniform = SpatialSafetyEnvelope(
        vehicle_radius_m=envelope.vehicle_radius_m,
        safety_margin_m=(
            envelope.safety_margin_m + envelope.perception_mapping_error_m
            + envelope.vehicle_localization_error_m + envelope.control_tracking_error_m
            + envelope.dynamic_motion_allowance_m
        ),
    )
    uniform_error = None
    uniform_plan = None
    try:
        uniform_plan = EnergyAwarePlanner(corridor, planner_config(uniform)).plan(start)
    except ValueError as exc:
        uniform_error = str(exc)
    corridor.save(output / "static_corridor_grid.npz")
    corridor.render(output / "static_corridor_grid.png")
    (output / "layer_aware_corridor_plan.json").write_text(
        json.dumps(split_plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    EnergyAwarePlanner(corridor, planner_config(envelope)).render_plan(
        split_plan, output / "layer_aware_corridor_route.png", scale=2
    )
    result = {
        "schema": "sanitation-spatial-safety-demo/1",
        "evidence_scope": "synthetic",
        "envelope": envelope.to_dict(),
        "dynamic_obstacle_scenario": {
            "under_budget": {"summary": low_plan.to_dict()["summary"], "acceptance": low_report},
            "measured_budget": {"summary": measured_plan.to_dict()["summary"], "acceptance": measured_report},
            "checks": {
                "under_budget_rejected": not low_report["passed"],
                "measured_budget_passed": measured_report["passed"],
            },
        },
        "static_corridor_scenario": {
            "layer_aware": {"summary": split_plan.to_dict()["summary"], "acceptance": split_report},
            "uniform_worst_case_route_available": uniform_plan is not None and bool(uniform_plan.legs),
            "uniform_worst_case_error": uniform_error,
            "checks": {
                "layer_aware_route_passed": split_report["passed"],
                "uniform_overinflation_blocks_service": uniform_plan is None or not uniform_plan.legs,
            },
        },
        "passed": (
            not low_report["passed"] and measured_report["passed"] and split_report["passed"]
            and (uniform_plan is None or not uniform_plan.legs)
        ),
        "scope": "Deterministic software regression only; target-vehicle measurements remain mandatory.",
    }
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()

