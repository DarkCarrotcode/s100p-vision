from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import export_plan
from sanitation_vision.plan_evaluation import cleaning_segments, evaluate_plan
from sanitation_vision.planning import (
    CleaningTarget, EnergyAwarePlanner, PlanLeg, PlannerConfig, RoutePlan,
)


def _build_plan(grid: SemanticOccupancyGrid, clean_lead_m: float) -> tuple[EnergyAwarePlanner, RoutePlan]:
    config = PlannerConfig(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        cruise_speed_mps=1.0,
        cautious_speed_mps=0.45,
        cleaning_speed_mps=0.45,
        clean_lead_m=clean_lead_m,
        angular_speed_deg_s=90.0,
        cleaner_power_w=180.0,
    )
    planner = EnergyAwarePlanner(grid, config)
    target_cell = grid.world_to_cell(1.0, 0.2)
    assert target_cell is not None
    target = CleaningTarget(0, target_cell[0], target_cell[1], 1.0, 0.2, 1.8, 9)
    plan = RoutePlan(
        start=Pose2D(0.0, 0.0, 0.0),
        source_map_revision=grid.revision,
        safety_envelope=planner.safety_envelope.to_dict(),
        speed_profile=planner._speed_profile_dict(),
        legs=[PlanLeg(
            target=target,
            cells=[],
            waypoints_xy_m=[(0.0, 0.0), (1.0, 0.0), (1.0, 0.2)],
            search_cost=1.2,
        )],
    )
    planner._build_commands(plan)
    plan.optimization_score = plan.estimated_energy_wh + config.time_priority_wh_per_s * plan.estimated_time_s
    return planner, plan


def _draw(path: Path, safe: dict, fault: dict) -> None:
    image = Image.new("RGB", (900, 440), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 20), "Multi-segment cleaner lead: green=cleaner on, gray=travel", fill="black")
    scale = 500.0
    origin_x = 120
    for row, (name, payload) in enumerate((("safe 0.8 m lead", safe), ("fault: final 0.2 m only", fault))):
        origin_y = 140 + row * 180
        points = [(origin_x, origin_y), (origin_x + scale, origin_y), (origin_x + scale, origin_y - 0.2 * scale)]
        draw.line(points, fill=(130, 130, 130), width=14, joint="curve")
        for start, end in cleaning_segments(payload):
            a = (origin_x + start[0] * scale, origin_y - start[1] * scale)
            b = (origin_x + end[0] * scale, origin_y - end[1] * scale)
            draw.line((a, b), fill=(20, 170, 80), width=8)
        draw.ellipse((points[-1][0] - 10, points[-1][1] - 10, points[-1][0] + 10, points[-1][1] + 10), fill=(230, 70, 55))
        draw.text((10, origin_y + 35), name, fill="black")
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic multi-segment cleaner-lead regression")
    parser.add_argument("--output-dir", default="output/multisegment_cleaning_demo_v1")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError("multi-segment cleaning demo outputs are immutable; choose a new version")
    output.mkdir(parents=True)

    grid = SemanticOccupancyGrid(GridConfig(
        width_m=4.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=-1.0, origin_y_m=-1.0,
    ))
    for _ in range(2):
        grid.update_litter([(1.0, 0.2)], label="leaf", score=0.9)
    grid.save(output / "truth_grid.npz")
    grid.render(output / "truth_grid.png")

    safe_planner, safe_plan = _build_plan(grid, 0.8)
    _, fault_plan = _build_plan(grid, 0.2)
    # Fault injection: the route contract requires 0.8 m, while the emitted
    # commands retain the old last-segment-only 0.2 m cleaner-on behavior.
    fault_plan.speed_profile["clean_lead_m"] = 0.8
    safe = safe_plan.to_dict()
    fault = fault_plan.to_dict()
    safe_acceptance = evaluate_plan(
        safe, grid,
        vehicle_radius_m=0.0, safety_margin_m=0.0,
        cleaning_radius_m=0.25, minimum_litter_observations=2,
        require_speed_transition_profile=True,
    )
    fault_acceptance = evaluate_plan(
        fault, grid,
        vehicle_radius_m=0.0, safety_margin_m=0.0,
        cleaning_radius_m=0.25, minimum_litter_observations=2,
        require_speed_transition_profile=True,
    )
    (output / "safe_plan.json").write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "fault_short_lead_plan.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
    export_plan(safe, output / "safe_plan.bin")
    _draw(output / "cleaning_paths.png", safe, fault)

    safe_cleaning_distance = sum(
        float(command["distance_m"]) for command in safe["commands"]
        if command.get("action") == "drive" and command.get("cleaning")
    )
    fault_cleaning_distance = sum(
        float(command["distance_m"]) for command in fault["commands"]
        if command.get("action") == "drive" and command.get("cleaning")
    )
    cleaner_on_turn_s = sum(
        abs(float(command["angle_deg"])) / safe_planner.config.angular_speed_deg_s
        for index, command in enumerate(safe["commands"])
        if command.get("action") == "turn"
        and any(
            earlier.get("action") == "set_cleaner" and earlier.get("enabled")
            for earlier in safe["commands"][:index]
        )
    )
    report = {
        "schema": "sanitation-multisegment-cleaning-demo/1",
        "evidence_scope": "synthetic",
        "route": {
            "waypoints_xy_m": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.2]],
            "path_length_m": 1.2,
            "final_segment_m": 0.2,
            "required_clean_lead_m": 0.8,
        },
        "safe_plan": {
            "cleaning_distance_m": safe_cleaning_distance,
            "cleaner_on_turn_s": cleaner_on_turn_s,
            "estimated_time_s": safe_plan.estimated_time_s,
            "estimated_energy_wh": safe_plan.estimated_energy_wh,
            "acceptance": safe_acceptance,
        },
        "fault_last_segment_only": {
            "cleaning_distance_m": fault_cleaning_distance,
            "acceptance": fault_acceptance,
        },
        "checks": {
            "safe_cleaning_spans_two_segments": len(cleaning_segments(safe)) == 2,
            "safe_cleaning_distance_is_0_8_m": abs(safe_cleaning_distance - 0.8) <= 1e-9,
            "cleaner_remains_on_through_turn": abs(cleaner_on_turn_s - 1.0) <= 1e-9,
            "safe_plan_passes": safe_acceptance["passed"],
            "fault_still_covers_target_center": fault_acceptance["checks"]["litter_coverage"],
            "fault_fails_cleaning_lead": not fault_acceptance["checks"]["cleaning_lead_distance"],
        },
        "scope": "Synthetic command/acceptance regression. Cleaner spin-up dynamics and pickup effectiveness require target-vehicle trials.",
    }
    report["passed"] = all(report["checks"].values())
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output), "passed": report["passed"],
        "safe_cleaning_distance_m": safe_cleaning_distance,
        "fault_cleaning_distance_m": fault_cleaning_distance,
        "fault_lead_shortfall_m": fault_acceptance["maximum_cleaning_lead_shortfall_m"],
    }, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
