from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import export_plan
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def _fault_remove_preview(plan: dict) -> dict:
    unsafe = deepcopy(plan)
    rewritten = []
    for command in unsafe["commands"]:
        near_start = command.get("near_obstacle_start_m")
        if (
            command.get("action") == "drive"
            and near_start is not None
            and float(near_start) > 1e-9
        ):
            preview = float(near_start)
            prefix = deepcopy(command)
            prefix.update({
                "distance_m": preview,
                "speed_mps": float(unsafe["speed_profile"]["cruise_speed_mps"]),
                "speed_zone": "cruise",
                "near_obstacle_start_m": None,
            })
            suffix = deepcopy(command)
            suffix.update({
                "distance_m": float(command["distance_m"]) - preview,
                "speed_mps": float(unsafe["speed_profile"]["cautious_speed_mps"]),
                "speed_zone": "near_obstacle",
                "near_obstacle_start_m": 0.0,
            })
            rewritten.extend([prefix, suffix])
        else:
            rewritten.append(deepcopy(command))
    for command_id, command in enumerate(rewritten):
        command["id"] = command_id
    unsafe["commands"] = rewritten
    unsafe["plan_id"] = "fault-no-preview"
    return unsafe


def _draw_profile(path: Path, safe: dict, unsafe: dict) -> None:
    width, height = 1100, 330
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    left, right = 80, width - 40
    route_length = float(safe["summary"]["path_length_m"])
    scale = (right - left) / route_length
    colors = {
        "cruise": (40, 115, 220),
        "braking_preview": (245, 155, 45),
        "near_obstacle": (220, 55, 55),
        "gap_merge": (180, 125, 40),
    }
    draw.text((left, 20), "Speed command profile: blue=cruise, orange=braking preview, red=near obstacle", fill="black")
    for row, (name, plan) in enumerate((("safe", safe), ("fault: no preview", unsafe))):
        y = 90 + row * 105
        draw.text((8, y - 8), name, fill="black")
        cursor = 0.0
        for command in plan["commands"]:
            if command.get("action") != "drive":
                continue
            distance = float(command["distance_m"])
            x0, x1 = left + cursor * scale, left + (cursor + distance) * scale
            color = colors.get(str(command.get("speed_zone")), (110, 110, 110))
            draw.rectangle((x0, y - 16, x1, y + 16), fill=color, outline="black")
            near_start = command.get("near_obstacle_start_m")
            if near_start is not None:
                near_x = x0 + float(near_start) * scale
                draw.rectangle((near_x, y - 16, x1, y + 16), fill=colors["near_obstacle"], outline="black")
            if command.get("cleaning"):
                draw.line((x0, y + 22, x1, y + 22), fill=(20, 155, 75), width=6)
            cursor += distance
        draw.text((left, y + 34), f"route={route_length:.2f} m; green underline=cleaner on", fill="black")
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic cautious-speed braking-preview regression")
    parser.add_argument("--output-dir", default="output/speed_transition_demo_v3")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError("speed transition demo outputs are immutable; choose a new version")
    output.mkdir(parents=True)

    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-2.0,
    ))
    obstacle = grid.world_to_cell(5.0, 0.55)
    assert obstacle is not None
    grid.static_log_odds[obstacle] = 5.0
    for _ in range(2):
        grid.update_litter([(10.0, 0.0)], label="litter", score=0.9)
    grid.save(str(output / "grid.npz"))
    grid.render(str(output / "grid.png"))

    config = PlannerConfig(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        extra_clearance_m=0.50,
        near_obstacle_cost_per_m=0.0,
        minimum_litter_observations=2,
        cleaning_radius_m=0.25,
        cruise_speed_mps=1.20,
        cautious_speed_mps=0.45,
        cleaning_speed_mps=0.45,
        cautious_deceleration_mps2=0.80,
        speed_command_latency_s=0.15,
    )
    planner = EnergyAwarePlanner(grid, config)
    route = planner.plan(Pose2D(1.0, 0.0, 0.0))
    safe = route.to_dict()
    (output / "safe_plan.json").write_text(
        json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    planner.render_plan(route, str(output / "safe_route.png"))
    export_plan(safe, output / "safe_plan.bin")

    unsafe = _fault_remove_preview(safe)
    (output / "fault_no_preview_plan.json").write_text(
        json.dumps(unsafe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    safe_acceptance = evaluate_plan(
        safe, grid,
        vehicle_radius_m=0.0, safety_margin_m=0.0,
        cleaning_radius_m=0.25, minimum_litter_observations=2,
        require_speed_transition_profile=True,
        verified_deceleration_mps2=0.80,
        verified_command_latency_s=0.15,
    )
    unsafe_acceptance = evaluate_plan(
        unsafe, grid,
        vehicle_radius_m=0.0, safety_margin_m=0.0,
        cleaning_radius_m=0.25, minimum_litter_observations=2,
        require_speed_transition_profile=True,
        verified_deceleration_mps2=0.80,
        verified_command_latency_s=0.15,
    )
    _draw_profile(output / "speed_profiles.png", safe, unsafe)

    drive_commands = [command for command in safe["commands"] if command["action"] == "drive"]
    cleaning_distance = sum(float(command["distance_m"]) for command in drive_commands if command["cleaning"])
    cleaning_time = sum(
        float(command["distance_m"]) / float(command["speed_mps"])
        for command in drive_commands if command["cleaning"]
    )
    all_cautious_time = route.path_length_m / config.cautious_speed_mps
    all_cautious_energy = (
        route.path_length_m * config.drive_energy_wh_per_m
        + all_cautious_time * config.idle_power_w / 3600.0
        + cleaning_time * config.cleaner_power_w / 3600.0
    )
    report = {
        "schema": "sanitation-speed-transition-demo/2",
        "evidence_scope": "synthetic",
        "configuration": {
            "cruise_speed_mps": config.cruise_speed_mps,
            "cautious_speed_mps": config.cautious_speed_mps,
            "cleaning_speed_mps": config.cleaning_speed_mps,
            "cautious_deceleration_mps2": config.cautious_deceleration_mps2,
            "speed_command_latency_s": config.speed_command_latency_s,
            "analytical_braking_preview_m": planner.cautious_braking_preview_m(),
        },
        "safe_plan": {
            **safe["summary"],
            "drive_commands": len(drive_commands),
            "cleaning_distance_m": cleaning_distance,
            "maximum_cleaning_speed_mps": max(
                float(command["speed_mps"]) for command in drive_commands if command["cleaning"]
            ),
            "acceptance": safe_acceptance,
        },
        "fault_no_preview": {
            "acceptance": unsafe_acceptance,
        },
        "all_cautious_counterfactual": {
            "estimated_time_s": all_cautious_time,
            "estimated_energy_wh": all_cautious_energy,
            "safe_plan_time_reduction_percent": 100.0 * (1.0 - route.estimated_time_s / all_cautious_time),
            "safe_plan_energy_reduction_percent": 100.0 * (1.0 - route.estimated_energy_wh / all_cautious_energy),
        },
        "checks": {
            "safe_plan_passes": safe_acceptance["passed"],
            "fault_is_rejected_for_short_preview": (
                not unsafe_acceptance["checks"]["speed_transition_profile"]
            ),
            "cleaning_speed_is_capped": all(
                float(command["speed_mps"]) <= config.cleaning_speed_mps + 1e-9
                for command in drive_commands if command["cleaning"]
            ),
            "open_road_retains_cruise": any(
                not command["cleaning"]
                and math.isclose(float(command["speed_mps"]), config.cruise_speed_mps)
                for command in drive_commands
            ),
            "route_beats_all_cautious_time": route.estimated_time_s < all_cautious_time,
        },
        "scope": "Synthetic motion-profile regression only. Deceleration, command latency, cleaning effectiveness and energy coefficients still require target-vehicle measurements.",
    }
    report["passed"] = all(report["checks"].values())
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output": str(output),
        "passed": report["passed"],
        "preview_m": planner.cautious_braking_preview_m(),
        "safe_time_s": route.estimated_time_s,
        "all_cautious_time_s": all_cautious_time,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
