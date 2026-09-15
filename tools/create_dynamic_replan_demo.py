from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import encode_ack, export_plan
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.plan_monitor import PlanValidityConfig, RollingPlanSupervisor
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def main() -> None:
    output = Path("output/dynamic_replan_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=10.0, height_m=6.0, resolution_m=0.10,
        origin_x_m=0.0, origin_y_m=-3.0,
    ))
    pose = Pose2D(1.0, 0.0, 0.0)
    for _ in range(2):
        grid.update_litter([(7.0, 0.0)], label="litter", score=0.8)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.20, safety_margin_m=0.20,
        extra_clearance_m=0.10, cleaning_radius_m=0.25,
        minimum_litter_observations=2,
    )
    initial_planner = EnergyAwarePlanner(grid, planner_config)
    initial_plan = initial_planner.plan(pose)
    initial_payload = initial_plan.to_dict()
    grid.save(output / "initial_grid.npz")
    grid.render(output / "initial_grid.png")
    initial_planner.render_plan(initial_plan, output / "initial_route.png", scale=3)
    (output / "initial_plan.json").write_text(json.dumps(initial_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    export_plan(initial_payload, output / "initial_plan.bin")

    supervisor = RollingPlanSupervisor(PlanValidityConfig(
        vehicle_radius_m=0.20, safety_margin_m=0.20,
        maximum_plan_age_s=5.0, maximum_map_age_s=0.50,
        maximum_path_deviation_m=0.40,
    ))
    supervisor.arm(initial_plan, now_s=0.0)
    # A newly confirmed person enters the centre of the issued straight route.
    grid.update_obstacle((pose.x_m, pose.y_m), [(4.0, 0.0)], dynamic=True, label="person", score=1.0)
    grid.save(output / "updated_grid.npz")
    grid.render(output / "updated_grid.png")
    event = supervisor.observe(grid, pose, now_s=0.20, last_map_update_s=0.20)
    (output / "preempt_stop.bin").write_bytes(bytes.fromhex(event["preempt_stop_hex"]))
    supervisor.acknowledge_preempt_stop(
        encode_ack(
            initial_plan.plan_id, 0xFFFFFFFF, "stop", preempt=True
        )
    )
    replacement = supervisor.replan(grid, pose, now_s=0.30, planner_config=planner_config)
    replacement_payload = replacement.to_dict()
    replacement_planner = EnergyAwarePlanner(grid, planner_config)
    replacement_planner.render_plan(replacement, output / "replacement_route.png", scale=3)
    (output / "replacement_plan.json").write_text(json.dumps(replacement_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    export_plan(replacement_payload, output / "replacement_plan.bin")

    initial_on_updated = evaluate_plan(
        initial_payload, grid,
        vehicle_radius_m=0.20, safety_margin_m=0.20,
        cleaning_radius_m=0.25,
    )
    replacement_on_updated = evaluate_plan(
        replacement_payload, grid,
        vehicle_radius_m=0.20, safety_margin_m=0.20,
        cleaning_radius_m=0.25,
    )
    result = {
        "schema": "sanitation-dynamic-replan-demo/1",
        "event": event,
        "old_plan_on_updated_truth": initial_on_updated,
        "replacement_plan_on_updated_truth": replacement_on_updated,
        "old_plan_id": initial_plan.plan_id,
        "replacement_plan_id": replacement.plan_id,
        "old_source_map_revision": initial_plan.source_map_revision,
        "replacement_source_map_revision": replacement.source_map_revision,
        "policy": "The replacement is generated only after the out-of-band preempt STOP is acknowledged.",
    }
    (output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if event["assessment"]["valid"] or initial_on_updated["passed"] or not replacement_on_updated["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
