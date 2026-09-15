from __future__ import annotations

from dataclasses import replace

import pytest

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import decode_frame, encode_ack
from sanitation_vision.plan_monitor import PlanValidityConfig, RollingPlanSupervisor, assess_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def make_plan():
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=10.0, height_m=6.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-3.0,
    ))
    grid.update_litter([(7.0, 0.0)], label="litter", score=1.0)
    pose = Pose2D(1.0, 0.0, 0.0)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.2, safety_margin_m=0.2,
        extra_clearance_m=0.1, cleaning_radius_m=0.25,
    )
    return grid, pose, planner_config, EnergyAwarePlanner(grid, planner_config).plan(pose)


def validity() -> PlanValidityConfig:
    return PlanValidityConfig(
        vehicle_radius_m=0.2,
        safety_margin_m=0.2,
        maximum_plan_age_s=5.0,
        maximum_map_age_s=0.5,
        maximum_path_deviation_m=0.4,
    )


def test_unchanged_fresh_route_remains_valid() -> None:
    grid, pose, _, plan = make_plan()
    result = assess_plan(
        plan, grid, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.9,
        config=validity(),
    )
    assert result.valid
    assert result.action == "continue"
    assert result.source_map_revision == grid.revision


def test_new_dynamic_obstacle_intruding_route_requires_preempt() -> None:
    grid, pose, _, plan = make_plan()
    grid.update_obstacle((pose.x_m, pose.y_m), [(4.0, 0.0)], dynamic=True, label="person", score=1.0)
    result = assess_plan(
        plan, grid, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.95,
        config=validity(),
    )
    assert not result.valid
    assert result.action == "preempt_stop_replan"
    assert not result.checks["dynamic_clearance"]
    assert result.current_map_revision > result.source_map_revision


def test_runtime_monitor_preempts_incompatible_obstacle_probability() -> None:
    grid, pose, _, plan = make_plan()
    result = assess_plan(
        plan, grid, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.9,
        config=replace(validity(), obstacle_probability=0.80),
    )
    assert not result.valid
    assert result.action == "preempt_stop_replan"
    assert not result.checks["obstacle_probability_compatible"]
    assert "obstacle_probability_compatible" in result.reasons


def test_same_revision_from_unrelated_map_lineage_requires_preempt() -> None:
    grid, pose, _, plan = make_plan()
    unrelated = SemanticOccupancyGrid(grid.config)
    unrelated.revision = grid.revision
    result = assess_plan(
        plan, unrelated, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.9,
        config=validity(),
    )
    assert not result.valid
    assert not result.checks["source_map_lineage_matches"]
    assert result.source_map_revision == result.current_map_revision
    assert result.source_map_lineage_id != result.current_map_lineage_id


def test_stale_map_and_large_path_deviation_each_invalidate_motion() -> None:
    grid, pose, _, plan = make_plan()
    stale = assess_plan(
        plan, grid, pose,
        now_s=2.0, plan_created_s=1.5, last_map_update_s=1.0,
        config=validity(),
    )
    assert not stale.checks["map_fresh"]
    deviated = assess_plan(
        plan, grid, Pose2D(1.0, 1.0, 0.0),
        now_s=2.0, plan_created_s=1.5, last_map_update_s=1.9,
        config=validity(),
    )
    assert not deviated.checks["path_deviation"]


def test_supervisor_requires_stop_ack_before_replacement_plan() -> None:
    grid, pose, planner_config, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    grid.update_obstacle((pose.x_m, pose.y_m), [(4.0, 0.0)], dynamic=True, label="person", score=1.0)
    event = supervisor.observe(grid, pose, now_s=0.2, last_map_update_s=0.2)
    assert event["state"] == "STOP_PENDING"
    stop = decode_frame(bytes.fromhex(event["preempt_stop_hex"]))
    assert stop.action == "stop"
    assert stop.preempt
    with pytest.raises(RuntimeError, match="acknowledged preempt"):
        supervisor.replan(grid, pose, now_s=0.3, planner_config=planner_config)
    with pytest.raises(ValueError, match="another plan"):
        supervisor.acknowledge_preempt_stop_development("0000000000000000")
    supervisor.acknowledge_preempt_stop_development(plan.plan_id)
    replacement = supervisor.replan(grid, pose, now_s=0.4, planner_config=planner_config)
    assert replacement.plan_id != plan.plan_id
    assert replacement.source_map_revision == grid.revision
    assert supervisor.state == "EXECUTING"


def test_all_targets_reached_transitions_to_hold_stop_even_if_map_is_old() -> None:
    grid, pose, _, plan = make_plan()
    target_ids = [leg.target.target_id for leg in plan.legs]
    result = assess_plan(
        plan, grid, pose,
        now_s=100.0, plan_created_s=0.0, last_map_update_s=0.0,
        reached_target_ids=target_ids,
        config=validity(),
    )
    assert result.valid
    assert result.action == "hold_stop"


def test_runtime_camera_timeout_uses_ack_gated_preempt_stop() -> None:
    grid, pose, planner_config, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    event = supervisor.observe_runtime_safety(
        motion_authorized=False,
        reasons=("camera_stale", "obstacle_result_stale"),
    )
    assert event["state"] == "STOP_PENDING"
    stop = decode_frame(bytes.fromhex(event["preempt_stop_hex"]))
    assert stop.action == "stop" and stop.preempt

    # Perception recovery alone cannot release the old route.
    recovered = supervisor.observe_runtime_safety(motion_authorized=True)
    assert recovered["state"] == "STOP_PENDING"
    with pytest.raises(RuntimeError, match="acknowledged preempt"):
        supervisor.replan(grid, pose, now_s=0.1, planner_config=planner_config)
    supervisor.acknowledge_preempt_stop_development(plan.plan_id)
    supervisor.replan(grid, pose, now_s=0.2, planner_config=planner_config)
    assert supervisor.state == "EXECUTING"


def test_runtime_rejection_requires_an_explicit_reason() -> None:
    _, _, _, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    with pytest.raises(ValueError, match="requires at least one"):
        supervisor.observe_runtime_safety(motion_authorized=False)


def test_unreachable_replan_interval_must_be_nonnegative_and_finite() -> None:
    for interval in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="must be nonnegative and finite"):
            RollingPlanSupervisor(replace(
                validity(),
                minimum_unreachable_replan_interval_s=interval,
            ))


def test_runtime_can_require_target_vehicle_motion_calibration() -> None:
    grid, pose, planner_config, plan = make_plan()
    strict = replace(validity(), require_target_vehicle_motion_qualification=True)
    rejected = assess_plan(
        plan, grid, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.9,
        config=strict,
    )
    assert not rejected.valid
    assert not rejected.checks["motion_profile_qualified"]

    qualified_config = replace(
        planner_config,
        speed_profile_provenance={
            "schema": "sanitation-motion-profile-calibration/2",
            "evidence_scope": "target_vehicle",
            "qualified": True,
        },
    )
    qualified_plan = EnergyAwarePlanner(grid, qualified_config).plan(pose)
    accepted = assess_plan(
        qualified_plan, grid, pose,
        now_s=1.0, plan_created_s=0.5, last_map_update_s=0.9,
        config=strict,
    )
    assert accepted.checks["motion_profile_qualified"]


def test_supervisor_commits_target_only_after_ordered_cleaning_drive_ack() -> None:
    grid, _, _, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    target_id = plan.legs[0].target.target_id
    checkpoint = next(
        command for command in plan.commands
        if command["action"] == "target_reached"
    )
    checkpoint_drive_id = checkpoint["ack_after_command_id"]
    committed = []
    for command in plan.commands:
        if command["action"] == "target_reached":
            continue
        event = supervisor.acknowledge_command(
            encode_ack(
                plan.plan_id,
                command["id"],
                command["action"],
                cleaning=bool(command.get("cleaning", False)),
            ),
            grid,
        )
        if command["id"] < checkpoint_drive_id:
            assert event["committed"] == []
            assert target_id not in supervisor.reached_target_ids
        if command["id"] == checkpoint_drive_id:
            committed = event["committed"]
            break
    assert committed and committed[0]["target_id"] == target_id
    assert committed[0]["cleared_cells"] > 0
    assert target_id in supervisor.reached_target_ids


def test_supervisor_rejects_out_of_order_ack_without_clearing_map() -> None:
    grid, _, _, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    before = grid.litter_score.copy()
    second_hardware = [
        command for command in plan.commands
        if command["action"] != "target_reached"
    ][1]
    with pytest.raises(ValueError, match="out of order"):
        supervisor.acknowledge_command(
            encode_ack(
                plan.plan_id,
                second_hardware["id"],
                second_hardware["action"],
                cleaning=bool(second_hardware.get("cleaning", False)),
            ),
            grid,
        )
    assert (grid.litter_score == before).all()


def test_supervisor_accepts_only_binary_preempt_completion_ack() -> None:
    grid, pose, _, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    grid.update_obstacle(
        (pose.x_m, pose.y_m), [(4.0, 0.0)],
        dynamic=True, label="person", score=1.0,
    )
    supervisor.observe(grid, pose, now_s=0.2, last_map_update_s=0.2)
    with pytest.raises(ValueError, match="invalid preempt"):
        supervisor.acknowledge_preempt_stop(
            encode_ack(plan.plan_id, 0xFFFFFFFF, "stop")
        )
    supervisor.acknowledge_preempt_stop(
        encode_ack(
            plan.plan_id, 0xFFFFFFFF, "stop", preempt=True
        )
    )
    assert supervisor.state == "REPLAN_REQUIRED"


def _acknowledge_complete_batch(
    supervisor: RollingPlanSupervisor,
    plan,
    grid: SemanticOccupancyGrid,
):
    event = None
    for command in plan.commands:
        if command["action"] == "target_reached":
            continue
        event = supervisor.acknowledge_command(
            encode_ack(
                plan.plan_id,
                command["id"],
                command["action"],
                cleaning=bool(command.get("cleaning", False)),
            ),
            grid,
        )
    assert event is not None
    assert event["batch_complete"]
    return event


def test_completed_stop_automatically_requests_each_deferred_target_batch() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0,
        height_m=4.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-2.0,
    ))
    grid.update_litter(
        [(1.5, 0.0), (2.5, 0.0), (3.5, 0.0), (4.5, 0.0), (5.5, 0.0)],
        label="litter",
        score=1.0,
    )
    planner_config = PlannerConfig(
        vehicle_radius_m=0.1,
        safety_margin_m=0.1,
        extra_clearance_m=0.0,
        cleaning_radius_m=0.15,
        maximum_targets=2,
        route_search_mode="exact",
        route_exact_max_targets=2,
    )
    pose = Pose2D(0.5, 0.0, 0.0)
    supervisor = RollingPlanSupervisor(validity())

    plan = EnergyAwarePlanner(grid, planner_config).plan(pose)
    assert len(plan.legs) == 2
    assert len(plan.deferred_targets) == 3
    supervisor.arm(plan, now_s=0.0)
    first = _acknowledge_complete_batch(supervisor, plan, grid)
    assert first["state"] == "REPLAN_REQUIRED"
    assert first["replan_reason"] == "deferred_targets_after_completed_stop"
    assert first["deferred_target_count"] == 3
    assert not first["mission_complete"]

    pose = Pose2D(plan.legs[-1].target.x_m, plan.legs[-1].target.y_m, 0.0)
    plan = supervisor.replan(
        grid,
        pose,
        now_s=1.0,
        planner_config=planner_config,
    )
    assert len(plan.legs) == 2
    assert len(plan.deferred_targets) == 1
    second = _acknowledge_complete_batch(supervisor, plan, grid)
    assert second["state"] == "REPLAN_REQUIRED"
    assert not second["mission_complete"]

    pose = Pose2D(plan.legs[-1].target.x_m, plan.legs[-1].target.y_m, 0.0)
    plan = supervisor.replan(
        grid,
        pose,
        now_s=2.0,
        planner_config=planner_config,
    )
    assert len(plan.legs) == 1
    assert not plan.deferred_targets
    final = _acknowledge_complete_batch(supervisor, plan, grid)
    assert final["state"] == "HOLDING_STOP"
    assert final["mission_complete"]
    assert final["replan_reason"] is None
    assert int((grid.litter_score >= planner_config.litter_threshold).sum()) == 0


def test_completed_stop_replans_post_plan_residual_litter_before_mission_complete() -> None:
    grid, pose, planner_config, plan = make_plan()
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)

    # This evidence is newer than the plan snapshot.  The cleaning commit must
    # preserve it, and final STOP must not turn that preserved residual into a
    # false mission-complete declaration.
    target = plan.legs[0].target
    grid.update_litter(
        [(target.x_m, target.y_m)],
        label="litter",
        score=1.0,
    )
    event = _acknowledge_complete_batch(supervisor, plan, grid)

    assert event["state"] == "REPLAN_REQUIRED"
    assert event["replan_reason"] == "new_or_residual_litter_after_completed_stop"
    assert event["pending_litter_cell_count"] > 0
    assert not event["mission_complete"]

    residual = supervisor.replan(
        grid,
        Pose2D(target.x_m - 0.5, target.y_m, 0.0),
        now_s=1.0,
        planner_config=planner_config,
    )
    assert residual.legs


def test_stopped_unreachable_target_retries_after_fresh_map_change_and_interval() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0,
        height_m=4.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-2.0,
    ))
    grid.update_litter([(6.0, 0.0)], label="litter", score=1.0)
    wall_col = grid.world_to_cell(4.0, 0.0)[1]
    grid.static_log_odds[:, wall_col] = 5.0
    planner_config = PlannerConfig(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        extra_clearance_m=0.0,
        cleaning_radius_m=0.2,
    )
    pose = Pose2D(1.0, 0.0, 0.0)
    plan = EnergyAwarePlanner(grid, planner_config).plan(pose)
    assert not plan.legs
    assert plan.unreachable_target_ids
    supervisor = RollingPlanSupervisor(validity())
    supervisor.arm(plan, now_s=0.0)
    assert supervisor.state == "HOLDING_STOP"

    # A map change alone is not enough to create a per-frame replan loop.
    grid.static_log_odds[:, wall_col] = -5.0
    grid.revision += 1
    early = supervisor.observe(
        grid,
        pose,
        now_s=1.0,
        last_map_update_s=1.0,
    )
    assert early["state"] == "HOLDING_STOP"

    retry = supervisor.observe(
        grid,
        pose,
        now_s=2.1,
        last_map_update_s=2.1,
    )
    assert retry["state"] == "REPLAN_REQUIRED"
    assert retry["replan_reason"] == "unreachable_targets_after_fresh_map_update"
    assert "preempt_stop_hex" not in retry

    replacement = supervisor.replan(
        grid,
        pose,
        now_s=2.1,
        planner_config=planner_config,
    )
    assert replacement.legs
    assert not replacement.unreachable_target_ids
    assert supervisor.state == "EXECUTING"
