from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.dynamic_tracking import (
    DynamicObservation,
    DynamicObstacleTracker,
    DynamicTrackerConfig,
)
from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import encode_ack, export_plan
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.plan_monitor import PlanValidityConfig, RollingPlanSupervisor, assess_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def main() -> None:
    output = Path("output/dynamic_prediction_demo_v11").resolve()
    expected = (
        output / "report.json",
        output / "initial_plan.json",
        output / "replacement_plan.json",
        output / "preempt_stop.bin",
    )
    if any(path.exists() for path in expected):
        raise FileExistsError("dynamic prediction demo outputs are immutable; choose a new version")
    output.mkdir(parents=True, exist_ok=True)

    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0,
        height_m=8.0,
        resolution_m=0.10,
        origin_x_m=0.0,
        origin_y_m=-4.0,
        dynamic_half_life_s=1.0,
    ))
    pose = Pose2D(1.0, 0.0, 0.0)
    for _ in range(2):
        grid.update_litter([(10.0, 0.0)], label="litter", score=0.9)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        extra_clearance_m=0.10,
        cleaning_radius_m=0.25,
        minimum_litter_observations=2,
    )
    validity_config = PlanValidityConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        maximum_plan_age_s=5.0,
        maximum_map_age_s=0.50,
        maximum_path_deviation_m=0.40,
    )
    initial_planner = EnergyAwarePlanner(grid, planner_config)
    initial_plan = initial_planner.plan(pose)
    initial_payload = initial_plan.to_dict()
    (output / "initial_plan.json").write_text(
        json.dumps(initial_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    initial_planner.render_plan(initial_plan, output / "initial_route.png", scale=3)
    export_plan(initial_payload, output / "initial_plan.bin")

    tracker = DynamicObstacleTracker(DynamicTrackerConfig(
        velocity_smoothing=1.0,
        prediction_horizon_s=3.0,
        prediction_step_s=0.25,
    ))
    first = DynamicObservation("person", 4.0, -3.0, 0.95, external_track_id=11)
    second = DynamicObservation("person", 4.0, -2.5, 0.95, external_track_id=11)
    tracker.update(0.0, [first])
    grid.update_obstacle((pose.x_m, pose.y_m), [(first.x_m, first.y_m)], dynamic=True, label="person", score=first.score)
    grid.decay_dynamic(0.5)
    tracking_update = tracker.update(0.5, [second])
    grid.update_obstacle((pose.x_m, pose.y_m), [(second.x_m, second.y_m)], dynamic=True, label="person", score=second.score)

    before_prediction = assess_plan(
        initial_plan,
        grid,
        pose,
        now_s=0.5,
        plan_created_s=0.0,
        last_map_update_s=0.5,
        config=validity_config,
    )
    grid.save(output / "current_only_grid.npz")
    grid.render(output / "current_only_grid.png")

    prediction = tracking_update.predictions[0]
    predicted_cells = grid.update_dynamic_prediction(
        (
            (point.x_m, point.y_m, point.radius_m, point.confidence)
            for point in prediction.points
        ),
        track_id=prediction.track_id,
        label=prediction.label,
        velocity_xy_mps=prediction.velocity_xy_mps,
    )
    grid.save(output / "predicted_grid.npz")
    grid.render(output / "predicted_grid.png")

    supervisor = RollingPlanSupervisor(validity_config)
    supervisor.arm(initial_plan, now_s=0.0)
    event = supervisor.observe(grid, pose, now_s=0.5, last_map_update_s=0.5)
    (output / "preempt_stop.bin").write_bytes(bytes.fromhex(event["preempt_stop_hex"]))
    supervisor.acknowledge_preempt_stop(
        encode_ack(
            initial_plan.plan_id, 0xFFFFFFFF, "stop", preempt=True
        )
    )
    replacement = supervisor.replan(grid, pose, now_s=0.6, planner_config=planner_config)
    replacement_payload = replacement.to_dict()
    (output / "replacement_plan.json").write_text(
        json.dumps(replacement_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    replacement_planner = EnergyAwarePlanner(grid, planner_config)
    replacement_planner.render_plan(replacement, output / "replacement_route.png", scale=3)
    export_plan(replacement_payload, output / "replacement_plan.bin")

    initial_on_prediction = evaluate_plan(
        initial_payload,
        grid,
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        cleaning_radius_m=0.25,
        require_speed_transition_profile=True,
    )
    replacement_on_prediction = evaluate_plan(
        replacement_payload,
        grid,
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        cleaning_radius_m=0.25,
        require_speed_transition_profile=True,
    )
    replacement_drive_commands = [
        command for command in replacement_payload["commands"] if command["action"] == "drive"
    ]
    replacement_turn_commands = [
        command for command in replacement_payload["commands"] if command["action"] == "turn"
    ]
    replacement_drive_speeds = sorted({
        float(command["speed_mps"]) for command in replacement_drive_commands
    })
    all_cautious_drive_time_s = sum(
        float(command["distance_m"]) / planner_config.cautious_speed_mps
        for command in replacement_drive_commands
    )
    turn_time_s = sum(
        abs(float(command["angle_deg"])) / planner_config.angular_speed_deg_s
        for command in replacement_turn_commands
    )
    all_cautious_cleaning_time_s = sum(
        float(command["distance_m"]) / planner_config.cautious_speed_mps
        for command in replacement_drive_commands
        if command["cleaning"]
    )
    all_cautious_time_s = all_cautious_drive_time_s + turn_time_s
    all_cautious_energy_wh = (
        replacement_payload["summary"]["path_length_m"] * planner_config.drive_energy_wh_per_m
        + sum(
            abs(float(command["angle_deg"])) * 3.141592653589793 / 180.0
            for command in replacement_turn_commands
        ) * planner_config.turn_energy_wh_per_rad
        + all_cautious_time_s * planner_config.idle_power_w / 3600.0
        + all_cautious_cleaning_time_s * planner_config.cleaner_power_w / 3600.0
    )
    localized_time_s = float(replacement_payload["summary"]["estimated_time_s"])
    localized_energy_wh = float(replacement_payload["summary"]["estimated_energy_wh"])
    time_saving_pct = 100.0 * (all_cautious_time_s - localized_time_s) / all_cautious_time_s
    energy_saving_pct = 100.0 * (all_cautious_energy_wh - localized_energy_wh) / all_cautious_energy_wh
    replacement_frame_count = (output / "replacement_plan.bin").stat().st_size // 40
    replacement_executable_commands = [
        command for command in replacement_payload["commands"]
        if command["action"] != "target_reached"
    ]
    report = {
        "schema": "sanitation-dynamic-prediction-demo/4",
        "evidence_scope": "synthetic",
        "tracking_update": tracking_update.to_dict(),
        "predicted_occupied_cells": predicted_cells,
        "assessment_before_prediction": before_prediction.to_dict(),
        "preempt_event_after_prediction": event,
        "initial_plan_on_predicted_grid": initial_on_prediction,
        "replacement_plan_on_predicted_grid": replacement_on_prediction,
        "route_comparison": {
            "initial_length_m": initial_payload["summary"]["path_length_m"],
            "replacement_length_m": replacement_payload["summary"]["path_length_m"],
            "initial_estimated_time_s": initial_payload["summary"]["estimated_time_s"],
            "replacement_estimated_time_s": replacement_payload["summary"]["estimated_time_s"],
            "initial_estimated_energy_wh": initial_payload["summary"]["estimated_energy_wh"],
            "replacement_estimated_energy_wh": replacement_payload["summary"]["estimated_energy_wh"],
            "all_cautious_replacement_time_s": all_cautious_time_s,
            "all_cautious_replacement_energy_wh": all_cautious_energy_wh,
            "localized_speed_time_saving_pct": time_saving_pct,
            "localized_speed_energy_saving_pct": energy_saving_pct,
            "replacement_drive_speeds_mps": replacement_drive_speeds,
            "replacement_drive_commands": len(replacement_drive_commands),
            "replacement_plan_records": len(replacement_payload["commands"]),
            "replacement_executable_commands": len(replacement_executable_commands),
            "replacement_mcu_frames": replacement_frame_count,
        },
        "checks": {
            "track_confirmed": len(tracking_update.predictions) == 1,
            "current_position_alone_keeps_route_valid": before_prediction.valid,
            "prediction_preempts_old_route": not event["assessment"]["valid"] and event["state"] == "STOP_PENDING",
            "preempt_frame_is_40_bytes": (output / "preempt_stop.bin").stat().st_size == 40,
            "old_route_fails_predicted_grid": not initial_on_prediction["passed"],
            "replacement_route_passes_predicted_grid": replacement_on_prediction["passed"],
            "replacement_braking_preview_passes": replacement_on_prediction["speed_transition"]["passed"],
            "localized_speed_zoning_uses_cruise_and_cautious": replacement_drive_speeds == [
                planner_config.cautious_speed_mps,
                planner_config.cruise_speed_mps,
            ],
            "localized_speed_zoning_reduces_time": time_saving_pct > 30.0,
            "localized_speed_zoning_reduces_energy": energy_saving_pct > 1.0,
            "one_mcu_frame_per_executable_command": replacement_frame_count
            == len(replacement_executable_commands),
        },
        "scope": (
            "Synthetic constant-velocity crossing regression. It validates anticipation, STOP/ACK and "
            "replanning semantics plus a 30% synthetic time-saving smoke gate, not target-vehicle tracking "
            "accuracy, cleaning effectiveness or pedestrian behavior prediction."
        ),
    }
    report["passed"] = all(report["checks"].values())
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "report": str(output / "report.json"),
        "passed": report["passed"],
        "route_comparison": report["route_comparison"],
        "checks": report["checks"],
    }, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
