from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import export_plan
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def main() -> None:
    output = Path("output/route_optimization_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=24.0, height_m=24.0, resolution_m=0.25,
        origin_x_m=-12.0, origin_y_m=-12.0,
    ))
    # Four separated service points form a case where nearest-neighbour order
    # creates a long final backtrack.  A central wall makes every comparison
    # use the same obstacle-aware A* rather than Euclidean shortcuts.
    for point in ((5.0, 8.0), (4.0, 3.0), (5.0, -1.0), (2.0, -8.0)):
        cell = grid.world_to_cell(*point)
        grid.litter_score[cell] = 1.0
        grid.litter_hits[cell] = 1
    for index in range(17):
        cell = grid.world_to_cell(3.0, -2.0 + 0.25 * index)
        grid.static_log_odds[cell] = 5.0
    grid.save(output / "truth_grid.npz")
    grid.render(output / "truth_grid.png")

    common = dict(
        vehicle_radius_m=0.35, safety_margin_m=0.25,
        extra_clearance_m=0.30, cleaning_radius_m=0.35,
        target_reward_weight=0.0, time_priority_wh_per_s=0.02,
    )
    plans = {}
    reports = {}
    variants = (
        ("greedy", {"route_search_mode": "beam", "route_beam_width": 1}),
        ("beam4", {"route_search_mode": "beam", "route_beam_width": 4}),
        ("exact", {"route_search_mode": "exact", "route_exact_max_targets": 4}),
    )
    for name, search in variants:
        planner = EnergyAwarePlanner(grid, PlannerConfig(**search, **common))
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        payload = plan.to_dict()
        plan_path = output / f"{name}_plan.json"
        plan_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        planner.render_plan(plan, output / f"{name}_route.png", scale=2)
        export_plan(payload, output / f"{name}_mcu.bin")
        reports[name] = evaluate_plan(
            payload, grid, vehicle_radius_m=common["vehicle_radius_m"],
            safety_margin_m=common["safety_margin_m"],
            cleaning_radius_m=common["cleaning_radius_m"], maximum_speed_mps=1.20,
        )
        plans[name] = {
            "summary": payload["summary"],
            "route_search": payload["route_search"],
        }

    greedy = plans["greedy"]["summary"]
    beam4 = plans["beam4"]["summary"]
    exact = plans["exact"]["summary"]
    comparison = {
        "schema": "sanitation-route-optimization-demo/2",
        "configuration": {
            **common,
            "auto_policy": "exact at or below 4 extracted targets; beam width 4 above 4",
        },
        "greedy": {**plans["greedy"], "acceptance": reports["greedy"]},
        "beam4": {**plans["beam4"], "acceptance": reports["beam4"]},
        "exact": {**plans["exact"], "acceptance": reports["exact"]},
        "improvement_exact_over_greedy": {
            "path_length_fraction": 1.0 - exact["path_length_m"] / greedy["path_length_m"],
            "estimated_time_fraction": 1.0 - exact["estimated_time_s"] / greedy["estimated_time_s"],
            "estimated_energy_fraction": 1.0 - exact["estimated_energy_wh"] / greedy["estimated_energy_wh"],
            "optimization_score_fraction": 1.0 - exact["optimization_score"] / greedy["optimization_score"],
        },
        "improvement_exact_over_beam4": {
            "path_length_fraction": 1.0 - exact["path_length_m"] / beam4["path_length_m"],
            "estimated_time_fraction": 1.0 - exact["estimated_time_s"] / beam4["estimated_time_s"],
            "estimated_energy_fraction": 1.0 - exact["estimated_energy_wh"] / beam4["estimated_energy_wh"],
            "optimization_score_fraction": 1.0 - exact["optimization_score"] / beam4["optimization_score"],
        },
        "scope": (
            "Synthetic deterministic regression for route ordering. Exact means globally minimal configured "
            "Wh-plus-time objective within the extracted target states and deterministic cached A* legs, not "
            "continuous-world global optimality. Energy coefficients still require target-vehicle BMS calibration "
            "and repeated paired route trials."
        ),
    }
    (output / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
