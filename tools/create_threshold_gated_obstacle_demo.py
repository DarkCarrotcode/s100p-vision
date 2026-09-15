from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


SCORE = 0.20
PLANNER_THRESHOLD = 0.62


def make_grid() -> SemanticOccupancyGrid:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=10.0,
        height_m=8.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-4.0,
        litter_confirmation_hits=2,
    ))
    grid.update_obstacle(
        (1.0, 0.0),
        [(4.0, -2.0), (4.0, 0.0), (4.0, 2.0)],
        dynamic=False,
        label="accepted_low_score_barrier",
        score=SCORE,
        timestamp_s=0.0,
    )
    for timestamp in (0.0, 0.5):
        grid.update_litter(
            [(7.0, 0.0)], label="litter", score=0.9, timestamp_s=timestamp
        )
    return grid


def legacy_score_scaled_counterfactual(grid: SemanticOccupancyGrid) -> None:
    """Replace endpoint evidence with the previous score-scaled formula."""
    occupied = grid.static_log_odds > 0.0
    legacy_log_odds = math.log(
        grid.config.occupied_probability / (1.0 - grid.config.occupied_probability)
    ) * SCORE
    grid.static_log_odds[occupied] = legacy_log_odds


def main() -> None:
    output = Path("output/threshold_gated_obstacle_demo_v1").resolve()
    output.mkdir(parents=True, exist_ok=True)
    truth = make_grid()
    legacy = make_grid()
    legacy_score_scaled_counterfactual(legacy)

    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        extra_clearance_m=0.0,
        cleaning_radius_m=0.30,
        minimum_litter_observations=2,
        route_search_mode="exact",
    )
    start = Pose2D(1.0, 0.0, 0.0)
    plans: dict[str, dict] = {}
    acceptance: dict[str, dict] = {}
    for name, planning_grid in (
        ("legacy_score_scaled", legacy),
        ("threshold_gated", truth),
    ):
        planner = EnergyAwarePlanner(planning_grid, planner_config)
        plan = planner.plan(start)
        payload = plan.to_dict()
        (output / f"{name}_plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        planner.render_plan(plan, output / f"{name}_route.png", scale=2)
        planning_grid.save(output / f"{name}_grid.npz")
        planning_grid.render(output / f"{name}_grid.png")
        plans[name] = payload["summary"]
        acceptance[name] = evaluate_plan(
            payload,
            truth,
            vehicle_radius_m=planner_config.vehicle_radius_m,
            safety_margin_m=planner_config.safety_margin_m,
            cleaning_radius_m=planner_config.cleaning_radius_m,
            maximum_speed_mps=planner_config.cruise_speed_mps,
        )

    center = truth.world_to_cell(4.0, 0.0)
    assert center is not None
    report = {
        "schema": "sanitation-threshold-gated-obstacle-demo/1",
        "scenario": {
            "accepted_detector_score": SCORE,
            "configured_occupied_probability": truth.config.occupied_probability,
            "planner_obstacle_probability": PLANNER_THRESHOLD,
            "barrier_contact_band_xy_m": [[4.0, -2.0], [4.0, 0.0], [4.0, 2.0]],
            "start_xy_m": [1.0, 0.0],
            "target_xy_m": [7.0, 0.0],
        },
        "legacy_score_scaled_counterfactual": {
            "barrier_center_probability": float(legacy.probabilities(False)[center]),
            "planner_marks_center_blocked": bool(
                legacy.probabilities(False)[center] >= PLANNER_THRESHOLD
            ),
            "plan": plans["legacy_score_scaled"],
            "independent_truth_acceptance": acceptance["legacy_score_scaled"],
        },
        "threshold_gated_fusion": {
            "barrier_center_probability": float(truth.probabilities(False)[center]),
            "planner_marks_center_blocked": bool(
                truth.probabilities(False)[center] >= PLANNER_THRESHOLD
            ),
            "plan": plans["threshold_gated"],
            "independent_truth_acceptance": acceptance["threshold_gated"],
        },
        "checks": {
            "legacy_is_visible_but_nonblocking": bool(
                legacy.probabilities(False)[center] < PLANNER_THRESHOLD
            ),
            "threshold_gated_is_blocking": bool(
                truth.probabilities(False)[center] >= PLANNER_THRESHOLD
            ),
            "legacy_route_rejected_on_independent_truth": not bool(
                acceptance["legacy_score_scaled"]["passed"]
            ),
            "threshold_gated_route_passes_independent_truth": bool(
                acceptance["threshold_gated"]["passed"]
            ),
        },
        "scope": (
            "Deterministic synthetic software regression. It verifies detector-threshold/map/planner "
            "semantics and independent grid-route collision checks, not camera recall, physical "
            "stopping distance, S100P latency or target-vehicle safety qualification."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
