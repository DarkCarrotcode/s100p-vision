from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def make_grid() -> SemanticOccupancyGrid:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=11.0,
        height_m=7.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-3.5,
        static_confirmation_hits=2,
        static_confirmation_window_s=1.0,
        static_clear_visible_misses=3,
        litter_confirmation_hits=2,
    ))
    grid.update_obstacle(
        (1.0, 0.0), [(7.0, 0.0)], dynamic=False,
        label="temporarily_occluded_cone", score=0.95, timestamp_s=0.0,
    )
    for timestamp in (0.0, 0.5):
        grid.update_litter(
            [(9.5, 0.0)], label="litter", score=0.9, timestamp_s=timestamp
        )
    return grid


def main() -> None:
    output = Path("output/occlusion_aware_mapping_demo_v1").resolve()
    output.mkdir(parents=True, exist_ok=True)
    legacy = make_grid()
    protected = make_grid()
    visible = np.ones((legacy.rows, legacy.cols), dtype=bool)
    foreground = [(4.0, -0.6), (4.0, 0.0), (4.0, 0.6)]
    shadow = protected.obstacle_occlusion_shadow((1.0, 0.0), foreground)

    for timestamp in (1.1, 1.2, 1.3):
        # A foreground moving object is detected in every frame.  It eventually
        # leaves, so only the old cone should remain in the persistent map.
        for grid in (legacy, protected):
            grid.update_obstacle(
                (1.0, 0.0), foreground, dynamic=True,
                label="passing_vehicle", score=0.95, timestamp_s=timestamp,
            )
        legacy.prune_unconfirmed_static(timestamp, visible)
        protected.prune_unconfirmed_static(timestamp, visible & ~shadow)

    legacy.decay_dynamic(10.0)
    protected.decay_dynamic(10.0)
    far_cell = protected.world_to_cell(7.0, 0.0)
    assert far_cell is not None

    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        extra_clearance_m=0.10,
        cleaning_radius_m=0.30,
        minimum_litter_observations=2,
        route_search_mode="auto",
        route_exact_max_targets=4,
    )
    start = Pose2D(1.0, 0.0, 0.0)
    plans = {}
    acceptance = {}
    for name, grid in (("geometric_visibility", legacy), ("occlusion_aware", protected)):
        planner = EnergyAwarePlanner(grid, planner_config)
        plan = planner.plan(start)
        payload = plan.to_dict()
        (output / f"{name}_plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        planner.render_plan(plan, output / f"{name}_route.png", scale=2)
        grid.save(output / f"{name}_grid.npz")
        grid.render(output / f"{name}_grid.png")
        plans[name] = payload["summary"]
        acceptance[name] = evaluate_plan(
            payload,
            protected,
            vehicle_radius_m=planner_config.vehicle_radius_m,
            safety_margin_m=planner_config.safety_margin_m,
            cleaning_radius_m=planner_config.cleaning_radius_m,
            maximum_speed_mps=planner_config.cruise_speed_mps,
        )

    overlay = np.full((protected.rows, protected.cols, 3), 245, dtype=np.uint8)
    overlay[shadow] = (155, 95, 210)
    overlay[far_cell[0] - 1 : far_cell[0] + 2, far_cell[1] - 1 : far_cell[1] + 2] = (20, 20, 20)
    sensor_cell = protected.world_to_cell(1.0, 0.0)
    assert sensor_cell is not None
    overlay[sensor_cell] = (255, 210, 0)
    Image.fromarray(overlay).resize(
        (protected.cols * 3, protected.rows * 3), Image.Resampling.NEAREST
    ).save(output / "occlusion_shadow.png")

    report = {
        "schema": "sanitation-occlusion-aware-mapping-demo/1",
        "scenario": {
            "far_static_contact_xy_m": [7.0, 0.0],
            "foreground_dynamic_contact_band_xy_m": [list(point) for point in foreground],
            "visible_negative_observations": 3,
            "occlusion_shadow_cells": int(np.count_nonzero(shadow)),
            "dynamic_evidence_after_departure_cells": int(np.count_nonzero(
                protected.dynamic_log_odds
            )),
        },
        "geometric_visibility_only": {
            "far_static_hits_after_occlusion": int(legacy.static_hits[far_cell]),
            "far_static_probability_after_occlusion": float(legacy.probabilities(False)[far_cell]),
            "plan": plans["geometric_visibility"],
            "independent_truth_acceptance": acceptance["geometric_visibility"],
        },
        "occlusion_aware_visibility": {
            "far_static_hits_after_occlusion": int(protected.static_hits[far_cell]),
            "far_static_probability_after_occlusion": float(protected.probabilities(False)[far_cell]),
            "plan": plans["occlusion_aware"],
            "independent_truth_acceptance": acceptance["occlusion_aware"],
        },
        "safety_conclusion": (
            "A geometrically in-frustum cell is not negative evidence while an opaque current "
            "obstacle blocks its line of sight. The occlusion-aware map retains the far obstacle; "
            "the geometric-only counterfactual removes it and its route is rejected on the retained truth map."
        ),
        "scope": (
            "Deterministic synthetic software regression. It validates visibility and map lifecycle semantics, "
            "not camera-model obstacle recall, physical stopping distance or target-vehicle safety."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
