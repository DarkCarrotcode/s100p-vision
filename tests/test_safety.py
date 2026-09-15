from __future__ import annotations

from argparse import Namespace
import json

import pytest

from sanitation_vision.geometry import Pose2D
from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.map_evaluation import (
    MAP_ACCEPTANCE_FIXED_THRESHOLDS,
    MAP_ACCEPTANCE_LIMITS,
)
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import evaluate_plan
from sanitation_vision.plan_monitor import PlanValidityConfig, assess_plan
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.safety import SpatialSafetyEnvelope
from sanitation_vision.cli import _planner_safety_kwargs
from tools.build_spatial_safety_envelope import build_envelope


def test_spatial_envelope_has_separate_static_and_dynamic_totals() -> None:
    envelope = SpatialSafetyEnvelope(
        vehicle_radius_m=0.35,
        safety_margin_m=0.10,
        perception_mapping_error_m=0.08,
        vehicle_localization_error_m=0.04,
        control_tracking_error_m=0.03,
        dynamic_motion_allowance_m=0.60,
    )
    assert envelope.uncertainty_allowance_m == pytest.approx(0.15)
    assert envelope.static_required_clearance_m == pytest.approx(0.60)
    assert envelope.dynamic_required_clearance_m == pytest.approx(1.20)
    assert SpatialSafetyEnvelope.from_dict(envelope.to_dict()) == envelope


def test_spatial_envelope_rejects_negative_or_tampered_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SpatialSafetyEnvelope(vehicle_radius_m=0.35, control_tracking_error_m=-0.01)
    payload = SpatialSafetyEnvelope().to_dict()
    payload["static_required_clearance_m"] += 0.01
    with pytest.raises(ValueError, match="inconsistent"):
        SpatialSafetyEnvelope.from_dict(payload)


def test_unqualified_file_requires_explicit_smoke_override(tmp_path) -> None:
    path = tmp_path / "example.json"
    path.write_text(json.dumps(SpatialSafetyEnvelope().to_dict()), encoding="utf-8")
    args = Namespace(safety_envelope=str(path), allow_unqualified_safety_envelope=False)
    with pytest.raises(ValueError, match="not qualified"):
        _planner_safety_kwargs(args)
    args.allow_unqualified_safety_envelope = True
    assert _planner_safety_kwargs(args)["vehicle_radius_m"] == pytest.approx(0.35)


def test_strict_acceptance_reports_real_qualification_state() -> None:
    truth = SemanticOccupancyGrid(GridConfig(
        width_m=4.0, height_m=3.0, resolution_m=0.1,
        origin_x_m=-0.5, origin_y_m=-1.5,
    ))
    qualified = SpatialSafetyEnvelope(provenance={"qualified_for_target_vehicle": True})
    candidate = _straight_plan()
    candidate["safety_envelope"] = qualified.to_dict()
    accepted = evaluate_plan(
        candidate, truth,
        require_plan_safety_envelope=True,
        require_target_vehicle_qualification=True,
        required_safety_provenance=qualified.provenance,
    )
    assert accepted["passed"]
    assert accepted["safety_qualification"] == {
        "required_for_this_run": True,
        "required_envelope_qualified_for_target_vehicle": True,
        "plan_envelope_qualified_for_target_vehicle": True,
    }
    unqualified = evaluate_plan(
        candidate, truth,
        require_plan_safety_envelope=True,
        require_target_vehicle_qualification=True,
    )
    assert not unqualified["checks"]["target_vehicle_safety_qualification"]


def test_planner_inflates_dynamic_obstacle_farther_than_static() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=0.0,
    ))
    static_cell = grid.world_to_cell(2.0, 1.0)
    dynamic_cell = grid.world_to_cell(6.0, 3.0)
    grid.static_log_odds[static_cell] = 5.0
    grid.dynamic_log_odds[dynamic_cell] = 5.0
    planner = EnergyAwarePlanner(grid, PlannerConfig(
        vehicle_radius_m=0.2,
        safety_margin_m=0.1,
        perception_mapping_error_m=0.1,
        dynamic_motion_allowance_m=0.2,
        extra_clearance_m=0.0,
    ))
    sr, sc = static_cell
    dr, dc = dynamic_cell
    assert planner.blocked[sr, sc + 5]
    assert not planner.blocked[sr, sc + 6]
    assert planner.blocked[dr, dc + 7]
    assert not planner.blocked[dr, dc + 8]


def _straight_plan() -> dict:
    return {
        "start": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
        "summary": {"path_length_m": 2.0},
        "legs": [{
            "target": {"x_m": 2.0, "y_m": 0.0},
            "waypoints_xy_m": [[0.0, 0.0], [2.0, 0.0]],
        }],
        "commands": [
            {"action": "drive", "distance_m": 1.2, "speed_mps": 1.0, "cleaning": False},
            {"action": "drive", "distance_m": 0.8, "speed_mps": 1.0, "cleaning": True},
            {"action": "target_reached", "target_id": 0},
            {"action": "stop"},
        ],
    }


def test_acceptance_checks_static_and_dynamic_clearance_separately() -> None:
    truth = SemanticOccupancyGrid(GridConfig(
        width_m=4.0, height_m=3.0, resolution_m=0.05,
        origin_x_m=-0.5, origin_y_m=-1.5,
    ))
    truth.update_obstacle((-0.5, 0.50), [(1.0, 0.50)], dynamic=False, label="wall", score=1.0)
    truth.update_obstacle((-0.5, 0.55), [(1.5, 0.55)], dynamic=True, label="person", score=1.0)
    report = evaluate_plan(
        _straight_plan(), truth,
        vehicle_radius_m=0.2,
        safety_margin_m=0.1,
        perception_mapping_error_m=0.05,
        control_tracking_error_m=0.05,
        dynamic_motion_allowance_m=0.2,
    )
    assert report["checks"]["static_collision_clearance"]
    assert not report["checks"]["dynamic_collision_clearance"]
    assert not report["checks"]["collision_clearance"]


def test_runtime_rejects_plan_created_with_smaller_safety_envelope() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-2.0,
    ))
    grid.update_litter([(6.0, 0.0)], label="litter", score=1.0)
    pose = Pose2D(1.0, 0.0, 0.0)
    plan = EnergyAwarePlanner(grid, PlannerConfig(
        vehicle_radius_m=0.2, safety_margin_m=0.1,
    )).plan(pose)
    assessment = assess_plan(
        plan, grid, pose,
        now_s=0.1, plan_created_s=0.0, last_map_update_s=0.1,
        config=PlanValidityConfig(
            vehicle_radius_m=0.2, safety_margin_m=0.1,
            perception_mapping_error_m=0.1,
        ),
    )
    assert not assessment.valid
    assert not assessment.checks["safety_envelope_compatible"]


def test_tracking_error_budget_tightens_online_deviation_gate() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-2.0,
    ))
    grid.update_litter([(6.0, 0.0)], label="litter", score=1.0)
    start = Pose2D(1.0, 0.0, 0.0)
    config = PlannerConfig(
        vehicle_radius_m=0.2, safety_margin_m=0.1,
        control_tracking_error_m=0.15,
    )
    plan = EnergyAwarePlanner(grid, config).plan(start)
    result = assess_plan(
        plan, grid, Pose2D(1.0, 0.2, 0.0),
        now_s=0.1, plan_created_s=0.0, last_map_update_s=0.1,
        config=PlanValidityConfig(
            vehicle_radius_m=0.2, safety_margin_m=0.1,
            control_tracking_error_m=0.15,
            maximum_path_deviation_m=0.5,
        ),
    )
    assert result.maximum_allowed_path_deviation_m == pytest.approx(0.15)
    assert not result.checks["path_deviation"]


def _write(path, payload) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_builder_derives_qualified_envelope_from_hashed_measurements(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    camera = _write(tmp_path / "camera.json", {
        "schema": "sanitation-camera-ground-calibration/1", "qualified": True,
        "evidence_scope": "target_vehicle",
        "validation": {"ground_error_m": {"p95": 0.08}},
    })
    map_payload = {
        "schema": "sanitation-map-acceptance/2", "passed": True,
        "evidence_scope": "target_vehicle",
        "obstacle_location_error": {"symmetric_p95_m": 0.15},
        "checks": {
            name: True for name in (
                "static_obstacle_iou", "dynamic_obstacle_iou", "combined_obstacle_recall",
                "litter_iou", "obstacle_location_p95_m", "pair_evidence_complete",
                "timestamps_synchronized", "coordinate_frames_match", "independent_truth_sources",
                "valid_masks_present", "critical_masks_present", "minimum_valid_coverage",
                "minimum_critical_valid_coverage", "minimum_pairs", "minimum_capture_groups",
                "minimum_sessions", "minimum_routes", "minimum_obstacle_truth_pairs",
                "minimum_dynamic_truth_pairs", "minimum_litter_truth_pairs",
                "minimum_critical_obstacle_truth_pairs", "minimum_critical_obstacle_components",
                "critical_obstacle_recall", "critical_obstacle_component_recall",
                "independent_truth_artifact",
            )
        },
        "gates": {**MAP_ACCEPTANCE_FIXED_THRESHOLDS, **MAP_ACCEPTANCE_LIMITS},
    }
    map_payload["acceptance_id"] = canonical_sha256(map_payload)
    mapping = _write(tmp_path / "map.json", map_payload)
    monkeypatch.setattr(
        "tools.build_spatial_safety_envelope.reproduce_target_map_acceptance",
        lambda payload: payload,
    )
    localization = _write(tmp_path / "localization.json", {
        "schema": "sanitation-localization-accuracy/1", "qualified": True,
        "evidence_scope": "target_vehicle",
        "position_error_m": {"p95": 0.04},
    })
    tracking = _write(tmp_path / "tracking.json", {
        "schema": "sanitation-control-tracking-accuracy/1", "qualified": True,
        "evidence_scope": "target_vehicle",
        "cross_track_error_m": {"p95": 0.03},
    })
    dynamic = _write(tmp_path / "dynamic.json", {
        "schema": "sanitation-dynamic-response/1", "qualified": True,
        "evidence_scope": "target_vehicle",
        "maximum_dynamic_obstacle_speed_mps": 1.5,
        "maximum_obstacle_age_s": 0.25,
        "reaction_time_s": {"p95": 0.10},
        "braking_time_s": {"p95": 0.20},
        "vehicle_stop_distance_m": {"p95": 0.35},
    })
    args = Namespace(
        camera_calibration_report=camera, map_acceptance_report=mapping,
        vehicle_localization_report=localization, control_tracking_report=tracking,
        dynamic_response_report=dynamic, vehicle_radius=0.35, safety_margin=0.10,
        perception_mapping_error=0.0, vehicle_localization_error=9.0,
        control_tracking_error=9.0, maximum_dynamic_obstacle_speed=9.0,
        maximum_obstacle_age=9.0, reaction_time=9.0, braking_time=9.0,
        vehicle_stop_distance=9.0,
    )
    envelope, checks = build_envelope(args)
    assert all(checks.values())
    # max(camera .08, map .15 - localization .04) avoids double-counting map localization.
    assert envelope.perception_mapping_error_m == pytest.approx(0.11)
    assert envelope.vehicle_localization_error_m == pytest.approx(0.04)
    assert envelope.control_tracking_error_m == pytest.approx(0.03)
    assert envelope.dynamic_motion_allowance_m == pytest.approx(1.175)
    assert all(len(item["sha256"]) == 64 for item in envelope.provenance["sources"].values())
