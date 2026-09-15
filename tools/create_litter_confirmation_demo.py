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
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def _grid(*, confirmation_radius_m: float = 0.30) -> SemanticOccupancyGrid:
    return SemanticOccupancyGrid(GridConfig(
        width_m=10.0,
        height_m=4.0,
        resolution_m=0.10,
        origin_x_m=0.0,
        origin_y_m=-2.0,
        litter_confirmation_hits=2,
        litter_confirmation_window_s=1.0,
        litter_confirmation_radius_m=confirmation_radius_m,
    ))


def _write_plan(planner: EnergyAwarePlanner, pose: Pose2D, path: Path) -> dict:
    plan = planner.plan(pose)
    payload = plan.to_dict()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    output = Path("output/litter_confirmation_demo_v2").resolve()
    expected = (
        output / "report.json",
        output / "legacy_plan.json",
        output / "confirmed_plan.json",
        output / "jitter_associated_plan.json",
    )
    if any(path.exists() for path in expected):
        raise FileExistsError("litter confirmation demo outputs are immutable; choose a new version")
    output.mkdir(parents=True, exist_ok=True)

    point = (8.0, 0.0)
    pose = Pose2D(1.0, 0.0, 0.0)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        minimum_litter_observations=2,
        cleaning_radius_m=0.25,
    )

    # Old/timeless behavior: two one-off observations, regardless of their
    # time separation, accumulate into a route target.
    legacy = _grid()
    legacy.update_litter([point], label="litter", score=0.9)
    legacy.update_litter([point], label="litter", score=0.9)
    legacy_planner = EnergyAwarePlanner(legacy, planner_config)
    legacy_plan = _write_plan(legacy_planner, pose, output / "legacy_plan.json")
    legacy.render(output / "legacy_accumulation_grid.png")

    # Timestamped behavior: the first unconfirmed hit expires before the
    # second hit arrives, so no wasteful cleaning route is produced.
    separated = _grid()
    separated.update_litter([point], label="litter", score=0.9, timestamp_s=0.0)
    expired_cells = separated.prune_unconfirmed_litter(2.0)
    separated.update_litter([point], label="litter", score=0.9, timestamp_s=2.0)
    separated_planner = EnergyAwarePlanner(separated, planner_config)
    separated_plan = _write_plan(
        separated_planner, pose, output / "separated_hits_plan.json"
    )
    separated.save(output / "separated_hits_grid.npz")
    separated.render(output / "separated_hits_grid.png")

    # Two different frames observe the same item 0.35 m apart. Their 3x3
    # contact footprints do not overlap at 0.10 m resolution. A bounded 0.30 m
    # cell-to-footprint association recovers the temporal confirmation.
    jitter_points = ((5.0, 0.0), (5.35, 0.0))
    strict_cells = _grid(confirmation_radius_m=0.0)
    strict_cells.update_litter(
        [jitter_points[0]], label="litter", score=0.9, timestamp_s=0.0
    )
    strict_cells.update_litter(
        [jitter_points[1]], label="litter", score=0.9, timestamp_s=0.2
    )
    strict_plan = _write_plan(
        EnergyAwarePlanner(strict_cells, planner_config),
        pose,
        output / "jitter_without_association_plan.json",
    )

    associated_cells = _grid(confirmation_radius_m=0.30)
    associated_cells.update_litter(
        [jitter_points[0]], label="litter", score=0.9, timestamp_s=0.0
    )
    associated_cells.update_litter(
        [jitter_points[1]], label="litter", score=0.9, timestamp_s=0.2
    )
    associated_planner = EnergyAwarePlanner(associated_cells, planner_config)
    associated_plan_object = associated_planner.plan(pose)
    associated_plan = associated_plan_object.to_dict()
    (output / "jitter_associated_plan.json").write_text(
        json.dumps(associated_plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    associated_planner.render_plan(
        associated_plan_object, output / "jitter_associated_route.png", scale=3
    )
    export_plan(associated_plan, output / "jitter_associated_plan.bin")
    associated_cells.save(output / "jitter_associated_grid.npz")
    associated_cells.render(output / "jitter_associated_grid.png")

    duplicate_frame = _grid(confirmation_radius_m=0.30)
    duplicate_frame.update_litter(
        [jitter_points[0]], label="litter", score=0.9, timestamp_s=0.0
    )
    duplicate_frame.update_litter(
        [jitter_points[1]], label="leaf", score=0.8, timestamp_s=0.0
    )
    duplicate_plan = _write_plan(
        EnergyAwarePlanner(duplicate_frame, planner_config),
        pose,
        output / "same_frame_duplicate_plan.json",
    )

    # Real-target behavior: two prompt observations confirm the target; it
    # then persists despite a long time gap and is cleared only after ACK.
    confirmed = _grid()
    confirmed.update_litter([point], label="leaf", score=0.9, timestamp_s=0.0)
    confirmed.update_litter([point], label="leaf", score=0.9, timestamp_s=0.5)
    confirmed_pruned_cells = confirmed.prune_unconfirmed_litter(100.0)
    confirmed_planner = EnergyAwarePlanner(confirmed, planner_config)
    confirmed_plan_object = confirmed_planner.plan(pose)
    confirmed_plan = confirmed_plan_object.to_dict()
    (output / "confirmed_plan.json").write_text(
        json.dumps(confirmed_plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    confirmed_planner.render_plan(
        confirmed_plan_object, output / "confirmed_route.png", scale=3
    )
    export_plan(confirmed_plan, output / "confirmed_plan.bin")
    confirmed.save(output / "confirmed_before_ack_grid.npz")
    reached_ids = [leg.target.target_id for leg in confirmed_plan_object.legs]
    committed = confirmed_planner.apply_cleaning_feedback(
        confirmed_plan_object, reached_ids
    )
    confirmed.save(output / "confirmed_after_ack_grid.npz")
    confirmed.render(output / "confirmed_after_ack_grid.png")

    legacy_summary = legacy_plan["summary"]
    separated_summary = separated_plan["summary"]
    confirmed_summary = confirmed_plan["summary"]
    report = {
        "schema": "sanitation-litter-confirmation-demo/2",
        "evidence_scope": "synthetic",
        "configuration": {
            "confirmation_hits": 2,
            "confirmation_window_s": 1.0,
            "confirmation_radius_m": 0.30,
            "observation_point_xy_m": list(point),
            "start_pose": {"x_m": pose.x_m, "y_m": pose.y_m, "yaw_deg": pose.yaw_deg},
        },
        "separated_one_off_hits": {
            "timestamps_s": [0.0, 2.0],
            "expired_cells_before_second_hit": expired_cells,
            "remaining_max_hits": int(separated.litter_hits.max()),
            "planned_targets": separated_summary["visited_targets"],
            "planned_path_m": separated_summary["path_length_m"],
            "estimated_energy_wh": separated_summary["estimated_energy_wh"],
        },
        "timeless_legacy_comparison": {
            "planned_targets": legacy_summary["visited_targets"],
            "unnecessary_path_m_if_both_hits_were_accumulated": legacy_summary["path_length_m"],
            "unnecessary_estimated_time_s": legacy_summary["estimated_time_s"],
            "unnecessary_estimated_energy_wh": legacy_summary["estimated_energy_wh"],
        },
        "projection_jitter": {
            "timestamps_s": [0.0, 0.2],
            "projected_points_xy_m": [list(value) for value in jitter_points],
            "centre_separation_m": 0.35,
            "strict_cell_overlap_targets": strict_plan["summary"]["visited_targets"],
            "spatial_association_targets": associated_plan["summary"]["visited_targets"],
            "associated_max_hits": int(associated_cells.litter_hits.max()),
            "associated_path_m": associated_plan["summary"]["path_length_m"],
            "same_frame_duplicate_max_hits": int(duplicate_frame.litter_hits.max()),
            "same_frame_duplicate_targets": duplicate_plan["summary"]["visited_targets"],
        },
        "promptly_confirmed_target": {
            "timestamps_s": [0.0, 0.5],
            "cells_pruned_at_100_s": confirmed_pruned_cells,
            "planned_targets": confirmed_summary["visited_targets"],
            "planned_path_m": confirmed_summary["path_length_m"],
            "estimated_energy_wh": confirmed_summary["estimated_energy_wh"],
            "mcu_frames": (output / "confirmed_plan.bin").stat().st_size // 40,
            "clean_ack": committed,
            "remaining_litter_cells_after_ack": int(
                ((confirmed.litter_hits > 0) | (confirmed.litter_score > 0.0)).sum()
            ),
        },
        "checks": {
            "separated_hits_do_not_confirm": int(separated.litter_hits.max()) == 1,
            "separated_hits_do_not_create_route": separated_summary["visited_targets"] == 0,
            "legacy_accumulation_would_create_route": legacy_summary["visited_targets"] == 1,
            "strict_cells_miss_jittered_pair": strict_plan["summary"]["visited_targets"] == 0,
            "spatial_association_confirms_jittered_pair": associated_plan["summary"]["visited_targets"] == 1,
            "same_frame_duplicates_do_not_confirm": (
                int(duplicate_frame.litter_hits.max()) == 1
                and duplicate_plan["summary"]["visited_targets"] == 0
            ),
            "prompt_hits_confirm_target": confirmed_summary["visited_targets"] == 1,
            "confirmed_target_survives_time_gap": confirmed_pruned_cells == 0,
            "confirmed_plan_has_mcu_frames": (output / "confirmed_plan.bin").stat().st_size > 0,
            "clean_ack_clears_target": int(
                ((confirmed.litter_hits > 0) | (confirmed.litter_score > 0.0)).sum()
            ) == 0,
        },
        "scope": (
            "Synthetic lifecycle regression. It proves timestamp-window, bounded spatial association, "
            "same-frame de-duplication and ACK semantics, not target-vehicle precision or energy savings."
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
