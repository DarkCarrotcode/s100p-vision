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


def _grid() -> SemanticOccupancyGrid:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0,
        height_m=6.0,
        resolution_m=0.10,
        origin_x_m=0.0,
        origin_y_m=-3.0,
        static_confirmation_hits=2,
        static_confirmation_window_s=1.0,
    ))
    for _ in range(2):
        grid.update_litter([(10.0, 0.0)], label="litter", score=0.9)
    return grid


def _plan(
    grid: SemanticOccupancyGrid,
    config: PlannerConfig,
    pose: Pose2D,
    output: Path,
    name: str,
) -> tuple[dict, dict]:
    planner = EnergyAwarePlanner(grid, config)
    plan = planner.plan(pose)
    payload = plan.to_dict()
    (output / f"{name}_plan.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    planner.render_plan(plan, output / f"{name}_route.png", scale=3)
    export_plan(payload, output / f"{name}_plan.bin")
    acceptance = evaluate_plan(
        payload,
        grid,
        vehicle_radius_m=config.vehicle_radius_m,
        safety_margin_m=config.safety_margin_m,
        cleaning_radius_m=config.cleaning_radius_m,
    )
    return payload, acceptance


def main() -> None:
    output = Path("output/static_confirmation_demo_v4").resolve()
    if (output / "report.json").exists():
        raise FileExistsError("static confirmation demo outputs are immutable; choose a new version")
    output.mkdir(parents=True, exist_ok=True)

    pose = Pose2D(1.0, 0.0, 0.0)
    obstacle_point = (5.0, 0.0)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        extra_clearance_m=0.10,
        minimum_litter_observations=2,
        cleaning_radius_m=0.25,
    )

    baseline = _grid()
    baseline_plan, baseline_acceptance = _plan(
        baseline, planner_config, pose, output, "baseline"
    )

    one_off = _grid()
    one_off.update_obstacle(
        (pose.x_m, pose.y_m),
        [obstacle_point],
        dynamic=False,
        label="cone",
        score=0.95,
        timestamp_s=0.0,
    )
    obstacle_cell = one_off.world_to_cell(*obstacle_point)
    immediate_probability = float(one_off.probabilities(False)[obstacle_cell])
    immediate_hits = int(one_off.static_hits[obstacle_cell])
    one_off_plan, one_off_acceptance = _plan(
        one_off, planner_config, pose, output, "one_off_immediate"
    )
    one_off.save(output / "one_off_immediate_grid.npz")
    one_off.render(output / "one_off_immediate_grid.png")
    full_view = one_off.static_hits >= 0
    visible_miss_results = []
    for timestamp in (1.01, 1.02):
        visible_miss_results.append({
            "timestamp_s": timestamp,
            "expired_cells": one_off.prune_unconfirmed_static(timestamp, full_view),
            "maximum_visible_misses": int(one_off.static_visible_misses.max()),
        })
    expired_cells = one_off.prune_unconfirmed_static(1.03, full_view)
    recovered_probability = float(one_off.probabilities(False)[obstacle_cell])
    recovered_plan, recovered_acceptance = _plan(
        one_off, planner_config, pose, output, "one_off_expired"
    )
    one_off.save(output / "one_off_expired_grid.npz")
    one_off.render(output / "one_off_expired_grid.png")

    off_view = _grid()
    off_view.update_obstacle(
        (pose.x_m, pose.y_m),
        [obstacle_point],
        dynamic=False,
        label="cone",
        score=0.95,
        timestamp_s=0.0,
    )
    off_view_pruned = off_view.prune_unconfirmed_static(
        10.0, off_view.static_hits < 0
    )
    off_view_cell = off_view.world_to_cell(*obstacle_point)
    off_view_probability = float(off_view.probabilities(False)[off_view_cell])

    confirmed = _grid()
    for timestamp in (0.0, 0.5):
        confirmed.update_obstacle(
            (pose.x_m, pose.y_m),
            [obstacle_point],
            dynamic=False,
            label="bollard",
            score=0.95,
            timestamp_s=timestamp,
        )
    confirmed_cell = confirmed.world_to_cell(*obstacle_point)
    confirmed_hits = int(confirmed.static_hits[confirmed_cell])
    confirmed_pruned = confirmed.prune_unconfirmed_static(
        100.0, confirmed.static_hits >= 0
    )
    confirmed_plan, confirmed_acceptance = _plan(
        confirmed, planner_config, pose, output, "confirmed"
    )
    confirmed.save(output / "confirmed_grid.npz")
    confirmed.render(output / "confirmed_grid.png")

    duplicate = _grid()
    duplicate_kwargs = dict(
        sensor_xy=(pose.x_m, pose.y_m),
        obstacle_points_xy=[obstacle_point],
        dynamic=False,
        label="cone",
        score=0.95,
        timestamp_s=0.0,
    )
    duplicate.update_obstacle(**duplicate_kwargs)
    duplicate_cell = duplicate.world_to_cell(*obstacle_point)
    duplicate_first_log_odds = float(duplicate.static_log_odds[duplicate_cell])
    duplicate.update_obstacle(**duplicate_kwargs)
    duplicate_hits = int(duplicate.static_hits[duplicate_cell])
    duplicate_second_log_odds = float(duplicate.static_log_odds[duplicate_cell])
    duplicate_expired = 0
    for timestamp in (1.01, 1.02, 1.03):
        duplicate_expired += duplicate.prune_unconfirmed_static(
            timestamp, duplicate.static_hits >= 0
        )

    summaries = {
        "baseline": baseline_plan["summary"],
        "one_off_immediate": one_off_plan["summary"],
        "one_off_expired": recovered_plan["summary"],
        "confirmed": confirmed_plan["summary"],
    }
    report = {
        "schema": "sanitation-static-confirmation-demo/4",
        "evidence_scope": "synthetic",
        "configuration": {
            "static_confirmation_hits": 2,
            "static_confirmation_window_s": 1.0,
            "static_clear_visible_misses": 3,
            "start_pose": {"x_m": pose.x_m, "y_m": pose.y_m, "yaw_deg": pose.yaw_deg},
            "obstacle_point_xy_m": list(obstacle_point),
        },
        "one_off_obstacle": {
            "immediate_probability": immediate_probability,
            "immediate_hits": immediate_hits,
            "expired_cells": expired_cells,
            "first_two_visible_misses": visible_miss_results,
            "probability_after_expiry": recovered_probability,
            "cells_pruned_while_outside_view": off_view_pruned,
            "probability_while_outside_view": off_view_probability,
            "immediate_plan": summaries["one_off_immediate"],
            "recovered_plan": summaries["one_off_expired"],
        },
        "confirmed_obstacle": {
            "hits": confirmed_hits,
            "cells_pruned_at_100_s": confirmed_pruned,
            "plan": summaries["confirmed"],
            "minimum_static_clearance_m": confirmed_acceptance["minimum_static_clearance_m"],
        },
        "same_frame_duplicate": {
            "hits_after_two_calls": duplicate_hits,
            "endpoint_log_odds_after_first": duplicate_first_log_odds,
            "endpoint_log_odds_after_second": duplicate_second_log_odds,
            "expired_cells": duplicate_expired,
        },
        "baseline_plan": summaries["baseline"],
        "acceptance": {
            "baseline": baseline_acceptance["passed"],
            "one_off_immediate": one_off_acceptance["passed"],
            "one_off_expired": recovered_acceptance["passed"],
            "confirmed": confirmed_acceptance["passed"],
        },
        "checks": {
            "single_frame_blocks_immediately": immediate_probability > planner_config.obstacle_probability,
            "single_frame_is_unconfirmed": immediate_hits == 1,
            "first_two_visible_misses_do_not_clear": all(
                row["expired_cells"] == 0 for row in visible_miss_results
            ),
            "single_frame_expires": expired_cells == 9 and recovered_probability == 0.5,
            "single_frame_does_not_expire_outside_view": (
                off_view_pruned == 0
                and off_view_probability > planner_config.obstacle_probability
            ),
            "route_returns_to_baseline_after_expiry": abs(
                recovered_plan["summary"]["path_length_m"]
                - baseline_plan["summary"]["path_length_m"]
            ) < 1e-9,
            "two_frames_confirm_static_obstacle": confirmed_hits == 2,
            "confirmed_obstacle_persists": confirmed_pruned == 0,
            "confirmed_route_is_safe": confirmed_acceptance["passed"],
            "same_frame_duplicate_does_not_confirm": duplicate_hits == 1,
            "same_frame_duplicate_does_not_reinforce_endpoint": abs(
                duplicate_second_log_odds - duplicate_first_log_odds
            ) < 1e-9,
            "same_frame_duplicate_still_expires": duplicate_expired == 9,
            "all_routes_pass_their_current_grid": all((
                baseline_acceptance["passed"],
                one_off_acceptance["passed"],
                recovered_acceptance["passed"],
                confirmed_acceptance["passed"],
            )),
        },
        "scope": (
            "Synthetic static-obstacle lifecycle regression. It validates immediate conservative blocking, "
            "three visible misses before provisional expiry, confirmation persistence and duplicate suppression; "
            "it is not target-vehicle safety evidence."
        ),
    }
    report["passed"] = all(report["checks"].values())
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
