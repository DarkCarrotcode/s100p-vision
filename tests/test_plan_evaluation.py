from __future__ import annotations

import pytest

from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.plan_evaluation import (
    cleaning_segments, command_leg_partition, evaluate_plan, sample_segment,
)


def plan():
    return {
        "start": {"x_m": 0, "y_m": 0, "yaw_deg": 0},
        "summary": {"path_length_m": 2.0},
        "legs": [{"target": {"x_m": 2, "y_m": 0}, "waypoints_xy_m": [[0, 0], [2, 0]]}],
        "commands": [
            {"action": "drive", "distance_m": 1.2, "speed_mps": 1.0, "cleaning": False},
            {"action": "drive", "distance_m": 0.8, "speed_mps": 1.0, "cleaning": True},
            {"action": "target_reached", "target_id": 0}, {"action": "stop"},
        ],
    }


def profiled_plan():
    payload = plan()
    payload["speed_profile"] = {
        "schema": "sanitation-speed-profile/1",
        "cruise_speed_mps": 1.2,
        "cautious_speed_mps": 0.45,
        "cleaning_speed_mps": 0.45,
        "clean_lead_m": 0.5,
        "cautious_deceleration_mps2": 0.8,
        "speed_command_latency_s": 0.15,
        "required_braking_preview_m": 0.9534375,
    }
    payload["commands"] = [
        {
            "action": "drive", "distance_m": 0.5, "speed_mps": 1.2,
            "cleaning": False, "speed_zone": "cruise", "route_segment_index": 0,
            "near_obstacle_start_m": None,
        },
        {
            "action": "drive", "distance_m": 1.0, "speed_mps": 0.45,
            "cleaning": False, "speed_zone": "braking_preview", "route_segment_index": 0,
            "near_obstacle_start_m": None,
        },
        {
            "action": "drive", "distance_m": 0.5, "speed_mps": 0.45,
            "cleaning": True, "speed_zone": "near_obstacle", "route_segment_index": 0,
            "near_obstacle_start_m": 0.0,
        },
        {"action": "target_reached", "target_id": 0}, {"action": "stop"},
    ]
    return payload


def grid():
    return SemanticOccupancyGrid(GridConfig(width_m=5, height_m=5, resolution_m=0.1, origin_x_m=-1, origin_y_m=-2.5))


def test_segment_sampling_includes_endpoints() -> None:
    points = sample_segment((0, 0), (1, 0), 0.3)
    assert points[0] == (0, 0) and points[-1] == (1, 0)


def test_cleaning_segment_is_final_approach() -> None:
    assert cleaning_segments(plan()) == [((1.2, 0.0), (2.0, 0.0))]


def test_cleaning_segments_follow_multiple_polyline_segments() -> None:
    payload = {
        "legs": [{"waypoints_xy_m": [[0, 0], [1, 0], [1, 1]]}],
        "commands": [
            {"action": "drive", "distance_m": 0.5, "cleaning": False},
            {"action": "drive", "distance_m": 0.5, "cleaning": True},
            {"action": "turn", "angle_deg": 90},
            {"action": "drive", "distance_m": 1.0, "cleaning": True},
            {"action": "target_reached", "target_id": 0},
        ],
    }
    assert cleaning_segments(payload) == [
        ((0.5, 0.0), (1.0, 0.0)),
        ((1.0, 0.0), (1.0, 1.0)),
    ]
    partition = command_leg_partition(payload)
    assert partition["partition_complete"]
    assert partition["maximum_error_m"] == 0.0


def test_safe_plan_covers_litter() -> None:
    truth = grid()
    truth.update_litter([(2.0, 0.0)], label="leaf", score=1.0)
    report = evaluate_plan(plan(), truth, vehicle_radius_m=0.1, safety_margin_m=0.1)
    assert report["passed"]
    assert report["litter_coverage"] == 1.0


def test_collision_and_speed_violation_fail() -> None:
    truth = grid()
    truth.update_obstacle((-0.5, 0), [(1.0, 0)], dynamic=False, label="wall", score=1.0)
    unsafe = plan()
    unsafe["commands"][0]["speed_mps"] = 2.0
    report = evaluate_plan(unsafe, truth, vehicle_radius_m=0.1, safety_margin_m=0.1, maximum_speed_mps=1.2)
    assert not report["passed"]
    assert not report["checks"]["collision_clearance"]
    assert not report["checks"]["speed_limit"]


def test_missing_cleaning_drive_fails_coverage() -> None:
    truth = grid()
    truth.update_litter([(2.0, 0.0)], label="leaf", score=1.0)
    missing = plan()
    missing["commands"][1]["cleaning"] = False
    report = evaluate_plan(missing, truth, vehicle_radius_m=0.1, safety_margin_m=0.1)
    assert not report["checks"]["litter_coverage"]


def test_command_length_must_match_geometric_route() -> None:
    truth = grid()
    inconsistent = plan()
    inconsistent["legs"][0]["waypoints_xy_m"] = [[0, 0], [2.2, 0]]
    report = evaluate_plan(inconsistent, truth)
    assert not report["checks"]["path_length_consistency"]
    assert report["command_vs_geometric_length_error_m"] > report["path_length_tolerance_m"]


def test_cleaning_distance_outside_leg_fails_consistency() -> None:
    truth = grid()
    malformed = plan()
    malformed["commands"][1]["distance_m"] = 2.8
    malformed["commands"][0]["distance_m"] = 0.2
    malformed["summary"]["path_length_m"] = 3.0
    report = evaluate_plan(malformed, truth)
    assert not report["checks"]["cleaning_path_consistency"]
    assert report["cleaning_length_error_m"] > 0.9


def test_strict_speed_transition_profile_accepts_sufficient_preview() -> None:
    truth = grid()
    truth.update_litter([(2.0, 0.0)], label="leaf", score=1.0)
    report = evaluate_plan(
        profiled_plan(), truth,
        vehicle_radius_m=0.1, safety_margin_m=0.1,
        require_speed_transition_profile=True,
        verified_deceleration_mps2=0.8,
        verified_command_latency_s=0.15,
    )
    assert report["passed"]
    assert report["speed_transition"]["transition_count"] == 1
    assert report["speed_transition"]["transitions"][0]["passed"]


def test_strict_speed_transition_profile_rejects_short_preview() -> None:
    truth = grid()
    truth.update_litter([(2.0, 0.0)], label="leaf", score=1.0)
    unsafe = profiled_plan()
    unsafe["commands"][0]["distance_m"] = 1.3
    unsafe["commands"][1]["distance_m"] = 0.2
    report = evaluate_plan(
        unsafe, truth,
        vehicle_radius_m=0.1, safety_margin_m=0.1,
        require_speed_transition_profile=True,
        verified_deceleration_mps2=0.8,
        verified_command_latency_s=0.15,
    )
    assert not report["checks"]["speed_transition_profile"]
    assert not report["speed_transition"]["transitions"][0]["passed"]


def test_strict_speed_transition_profile_rejects_missing_metadata() -> None:
    truth = grid()
    report = evaluate_plan(plan(), truth, require_speed_transition_profile=True)
    assert not report["checks"]["speed_transition_profile"]


def test_strict_speed_transition_profile_rejects_cleaning_overspeed() -> None:
    truth = grid()
    unsafe = profiled_plan()
    unsafe["commands"][2]["speed_mps"] = 0.8
    report = evaluate_plan(unsafe, truth, require_speed_transition_profile=True)
    assert not report["checks"]["speed_transition_profile"]
    assert "cleaning drive exceeds declared effective cleaning speed" in report["speed_transition"]["errors"]


def test_target_vehicle_motion_qualification_requires_calibration_provenance() -> None:
    truth = grid()
    unqualified = profiled_plan()
    report = evaluate_plan(
        unqualified, truth,
        require_speed_transition_profile=True,
        require_target_vehicle_motion_qualification=True,
    )
    assert not report["checks"]["target_vehicle_motion_qualification"]
    qualified = profiled_plan()
    qualified["speed_profile"].update({
        "qualified_for_target_vehicle": True,
        "provenance": {
            "schema": "sanitation-motion-profile-calibration/2",
            "evidence_scope": "target_vehicle",
            "qualified": True,
        },
    })
    accepted = evaluate_plan(
        qualified, truth,
        require_speed_transition_profile=True,
        require_target_vehicle_motion_qualification=True,
    )
    assert accepted["checks"]["target_vehicle_motion_qualification"]


def test_target_motion_qualification_binds_report_identity_and_cleaning_limit() -> None:
    truth = grid()
    qualified = profiled_plan()
    qualified["speed_profile"].update({
        "qualified_for_target_vehicle": True,
        "provenance": {
            "schema": "sanitation-motion-profile-calibration/2",
            "evidence_scope": "target_vehicle",
            "qualified": True,
            "report_id": "a" * 64,
        },
    })
    wrong_identity = evaluate_plan(
        qualified, truth,
        require_speed_transition_profile=True,
        require_target_vehicle_motion_qualification=True,
        verified_cleaning_speed_mps=0.45,
        required_motion_provenance={"report_id": "b" * 64},
    )
    assert not wrong_identity["checks"]["target_vehicle_motion_qualification"]
    assert not wrong_identity["speed_transition"]["required_motion_provenance_matches"]
    overspeed = evaluate_plan(
        qualified, truth,
        require_speed_transition_profile=True,
        require_target_vehicle_motion_qualification=True,
        verified_cleaning_speed_mps=0.40,
        required_motion_provenance={"report_id": "a" * 64},
    )
    assert not overspeed["checks"]["speed_transition_profile"]
    assert "declared effective cleaning speed exceeds verified vehicle limit" in overspeed["speed_transition"]["errors"]


def test_strict_profile_rejects_cleaning_lead_shortfall() -> None:
    truth = grid()
    short = profiled_plan()
    short["speed_profile"]["clean_lead_m"] = 0.8
    report = evaluate_plan(short, truth, require_speed_transition_profile=True)
    assert not report["checks"]["cleaning_lead_distance"]
    assert report["maximum_cleaning_lead_shortfall_m"] == pytest.approx(0.3)
