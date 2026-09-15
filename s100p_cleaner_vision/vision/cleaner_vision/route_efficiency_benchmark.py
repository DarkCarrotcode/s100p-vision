from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .vendor_runtime.geometry import Pose2D
from .vendor_runtime.mapping import GridConfig, SemanticOccupancyGrid
from .vendor_runtime.planning import CleaningTarget, EnergyAwarePlanner, PlannerConfig


REPORT_SCHEMA = "cleaner.vision-route-efficiency-benchmark/1.0"


def _target(grid: SemanticOccupancyGrid, target_id: int, x_m: float, y_m: float) -> CleaningTarget:
    row, col = grid.world_to_cell(x_m, y_m)
    x_cell, y_cell = grid.cell_to_world(row, col)
    return CleaningTarget(target_id, row, col, x_cell, y_cell, 1.0, 1)


def _summary(plan) -> dict[str, Any]:
    return {
        "target_order": [leg.target.target_id for leg in plan.legs],
        "path_length_m": plan.path_length_m,
        "total_turn_deg": plan.total_turn_deg,
        "estimated_time_s": plan.estimated_time_s,
        "estimated_energy_wh": plan.estimated_energy_wh,
        "optimization_score": plan.optimization_score,
        "plan_id": plan.plan_id,
        "route_search": plan.route_search,
        "controller_commands_withheld": len(plan.commands),
    }


def build_route_efficiency_report() -> dict[str, Any]:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=24.0,
        height_m=24.0,
        resolution_m=0.25,
        origin_x_m=-12.0,
        origin_y_m=-12.0,
    ))
    target_points = ((5.0, 8.0), (4.0, 3.0), (5.0, -1.0), (2.0, -8.0))
    targets = [
        _target(grid, target_id, x_m, y_m)
        for target_id, (x_m, y_m) in enumerate(target_points)
    ]
    common = dict(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        extra_clearance_m=0.0,
        cleaning_radius_m=0.01,
        candidate_targets=8,
        target_reward_weight=0.0,
        time_priority_wh_per_s=0.02,
        turn_cost_per_rad=0.0,
        unknown_cost_per_m=0.0,
        near_obstacle_cost_per_m=0.0,
    )

    def plan(width: int):
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            route_search_mode="beam", route_beam_width=width, **common
        ))
        planner.extract_targets = lambda: targets
        return planner.plan(Pose2D(0.0, 0.0, 0.0))

    greedy = plan(1)
    optimized = plan(24)
    greedy_summary = _summary(greedy)
    optimized_summary = _summary(optimized)
    energy_saving = 1.0 - optimized.estimated_energy_wh / greedy.estimated_energy_wh
    distance_saving = 1.0 - optimized.path_length_m / greedy.path_length_m
    if energy_saving <= 0.0 or distance_saving <= 0.0:
        raise RuntimeError("optimized route failed to improve the deterministic baseline")
    scenario = {
        "map": {
            "width_m": 24.0,
            "height_m": 24.0,
            "resolution_m": 0.25,
            "obstacles": [],
        },
        "start": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
        "targets_xy_m": [list(point) for point in target_points],
        "scope": "deterministic synthetic route-order regression; not target-vehicle energy calibration",
    }
    scenario_sha = hashlib.sha256(
        json.dumps(scenario, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    obstacle_grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0,
        height_m=8.0,
        resolution_m=0.10,
        origin_x_m=0.0,
        origin_y_m=-4.0,
    ))
    barrier = [(5.0, -1.0 + 0.1 * index) for index in range(21)]
    obstacle_grid.update_obstacle_endpoints(
        barrier,
        dynamic=False,
        label="static_barrier",
        score=0.90,
    )
    obstacle_target = _target(obstacle_grid, 0, 10.0, 0.0)
    obstacle_planner = EnergyAwarePlanner(obstacle_grid, PlannerConfig(
        vehicle_radius_m=0.30,
        safety_margin_m=0.20,
        extra_clearance_m=0.10,
        cleaning_radius_m=0.20,
        candidate_targets=1,
        route_search_mode="exact",
        route_exact_max_targets=1,
    ))
    obstacle_planner.extract_targets = lambda: [obstacle_target]
    obstacle_plan = obstacle_planner.plan(Pose2D(1.0, 0.0, 0.0))
    route_cells = [cell for leg in obstacle_plan.legs for cell in leg.cells]
    blocked_path_cells = sum(bool(obstacle_planner.blocked[cell]) for cell in route_cells)
    blocked_smoothed_segments = sum(
        not obstacle_planner._line_free(first, second)
        for leg in obstacle_plan.legs
        for first, second in zip(leg.cells, leg.cells[1:])
    )
    direct_cell = obstacle_grid.world_to_cell(5.0, 0.0)
    max_lateral_deviation = max(
        (abs(y_m) for leg in obstacle_plan.legs for _x_m, y_m in leg.waypoints_xy_m),
        default=0.0,
    )
    if (
        blocked_path_cells
        or blocked_smoothed_segments
        or direct_cell is None
        or not obstacle_planner.blocked[direct_cell]
    ):
        raise RuntimeError("obstacle-avoidance regression failed its inflated-grid invariant")
    return {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "scenario": scenario,
        "scenario_sha256": scenario_sha,
        "baseline": {"method": "beam_width_1_greedy_like", **greedy_summary},
        "optimized": {"method": "energy_objective_beam_width_24", **optimized_summary},
        "improvement": {
            "distance_fraction": distance_saving,
            "distance_percent": distance_saving * 100.0,
            "energy_fraction": energy_saving,
            "energy_percent": energy_saving * 100.0,
        },
        "obstacle_avoidance": {
            "scope": "deterministic synthetic inflated-occupancy regression",
            "barrier_x_m": 5.0,
            "barrier_y_range_m": [-1.0, 1.0],
            "vehicle_radius_m": 0.30,
            "safety_margin_m": 0.20,
            "extra_clearance_m": 0.10,
            "direct_line_blocked": True,
            "route_cells": len(route_cells),
            "blocked_path_cells": blocked_path_cells,
            "blocked_smoothed_segments": blocked_smoothed_segments,
            "maximum_lateral_deviation_m": max_lateral_deviation,
            "path_length_m": obstacle_plan.path_length_m,
            "estimated_energy_wh": obstacle_plan.estimated_energy_wh,
            "plan_id": obstacle_plan.plan_id,
            "controller_commands_withheld": len(obstacle_plan.commands),
        },
        "energy_model_qualified_for_target_vehicle": False,
        "controller_commands_exposed": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare deterministic greedy-like and energy-aware routes")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    report = build_route_efficiency_report()
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "distance_percent": report["improvement"]["distance_percent"],
        "energy_percent": report["improvement"]["energy_percent"],
        "motion_authorized": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
