from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from .mapping import SemanticOccupancyGrid
from .safety import SpatialSafetyEnvelope


def sample_segment(a: tuple[float, float], b: tuple[float, float], spacing_m: float) -> list[tuple[float, float]]:
    distance = math.dist(a, b)
    count = max(1, int(math.ceil(distance / spacing_m)))
    return [(a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count) for i in range(count + 1)]


def route_segments(plan: dict[str, Any]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments = []
    start = plan.get("start", {})
    previous = (float(start.get("x_m", 0.0)), float(start.get("y_m", 0.0)))
    for leg in plan.get("legs", []):
        points = [tuple(map(float, point)) for point in leg.get("waypoints_xy_m", [])]
        if points and math.dist(previous, points[0]) > 1e-9:
            segments.append((previous, points[0]))
        segments.extend(zip(points, points[1:]))
        if points:
            previous = points[-1]
    return list(segments)


def cleaning_segments(plan: dict[str, Any]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Map every cleaner-on drive interval onto its exact leg polyline."""
    legs = list(plan.get("legs", []))
    intervals: list[list[tuple[float, float]]] = [[] for _ in legs]
    leg_index = 0
    cursor = 0.0
    for command in plan.get("commands", []):
        if command.get("action") == "drive":
            distance = max(0.0, float(command.get("distance_m", 0.0)))
            if leg_index < len(intervals) and command.get("cleaning") and distance > 0.0:
                intervals[leg_index].append((cursor, cursor + distance))
            cursor += distance
        elif command.get("action") == "target_reached":
            leg_index += 1
            cursor = 0.0
    result = []
    for leg, clean_intervals in zip(legs, intervals):
        points = [tuple(map(float, point)) for point in leg.get("waypoints_xy_m", [])]
        if len(points) < 2 or not clean_intervals:
            continue
        path_cursor = 0.0
        for start, end in zip(points, points[1:]):
            length = math.dist(start, end)
            if length <= 1e-12:
                continue
            segment_start, segment_end = path_cursor, path_cursor + length
            for clean_start, clean_end in clean_intervals:
                overlap_start = max(segment_start, clean_start)
                overlap_end = min(segment_end, clean_end)
                if overlap_end <= overlap_start + 1e-12:
                    continue
                left = (overlap_start - segment_start) / length
                right = (overlap_end - segment_start) / length
                result.append((
                    (
                        start[0] + (end[0] - start[0]) * left,
                        start[1] + (end[1] - start[1]) * left,
                    ),
                    (
                        start[0] + (end[0] - start[0]) * right,
                        start[1] + (end[1] - start[1]) * right,
                    ),
                ))
            path_cursor = segment_end
    return result


def command_leg_partition(plan: dict[str, Any]) -> dict[str, Any]:
    """Check that drive distances are assigned to the intended target legs."""
    legs = list(plan.get("legs", []))
    commanded = [0.0 for _ in legs]
    cleaning_commanded = [0.0 for _ in legs]
    target_markers = 0
    extra_drive_m = 0.0
    leg_index = 0
    for command in plan.get("commands", []):
        action = command.get("action")
        if action == "drive":
            distance = float(command.get("distance_m", 0.0))
            if leg_index < len(commanded):
                commanded[leg_index] += distance
                if command.get("cleaning"):
                    cleaning_commanded[leg_index] += distance
            else:
                extra_drive_m += distance
        elif action == "target_reached":
            target_markers += 1
            leg_index += 1
    geometric = []
    for leg in legs:
        points = [tuple(map(float, point)) for point in leg.get("waypoints_xy_m", [])]
        geometric.append(sum(math.dist(a, b) for a, b in zip(points, points[1:])))
    errors = [abs(left - right) for left, right in zip(commanded, geometric)]
    return {
        "legs": len(legs),
        "target_markers": target_markers,
        "commanded_distance_m": commanded,
        "cleaning_commanded_distance_m": cleaning_commanded,
        "geometric_distance_m": geometric,
        "absolute_errors_m": errors,
        "maximum_error_m": max(errors, default=0.0),
        "extra_drive_after_last_target_m": extra_drive_m,
        "partition_complete": target_markers == len(legs) and abs(extra_drive_m) <= 1e-9,
    }


def _minimum_obstacle_distance(points: Iterable[tuple[float, float]], grid: SemanticOccupancyGrid, occupied: np.ndarray) -> tuple[float | None, int]:
    cells = np.argwhere(occupied)
    obstacle_xy = np.asarray([grid.cell_to_world(int(row), int(col)) for row, col in cells], dtype=float)
    minimum = math.inf
    outside = 0
    for point in points:
        if grid.world_to_cell(*point) is None:
            outside += 1
            continue
        if len(obstacle_xy):
            minimum = min(minimum, float(np.linalg.norm(obstacle_xy - np.asarray(point), axis=1).min()))
    return (None if math.isinf(minimum) else max(0.0, minimum - grid.config.resolution_m * math.sqrt(2) / 2), outside)


def evaluate_speed_transition_profile(
    plan: dict[str, Any],
    *,
    verified_deceleration_mps2: float,
    verified_command_latency_s: float,
    verified_cleaning_speed_mps: float | None = None,
    required_motion_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit cautious-speed preview encoded in a generated route plan.

    A ``braking_preview`` command starts the lower speed setpoint before a
    geometric ``near_obstacle`` interval.  This verifier checks both the
    planner assumptions and the actual contiguous preview distance.  Segment
    starts are treated as zero-speed starts because every straight primitive
    begins after the previous distance/turn primitive has completed and ACKed.
    """
    errors: list[str] = []
    if not math.isfinite(verified_deceleration_mps2) or verified_deceleration_mps2 <= 0.0:
        raise ValueError("verified_deceleration_mps2 must be positive and finite")
    if not math.isfinite(verified_command_latency_s) or verified_command_latency_s < 0.0:
        raise ValueError("verified_command_latency_s must be nonnegative and finite")
    if verified_cleaning_speed_mps is not None and (
        not math.isfinite(verified_cleaning_speed_mps) or verified_cleaning_speed_mps <= 0.0
    ):
        raise ValueError("verified_cleaning_speed_mps must be positive and finite")
    profile = plan.get("speed_profile")
    if not isinstance(profile, dict) or profile.get("schema") != "sanitation-speed-profile/1":
        return {
            "profile_present": False,
            "assumptions_conservative": False,
            "qualified_for_target_vehicle": False,
            "zones_valid": False,
            "transition_count": 0,
            "transitions": [],
            "errors": ["missing or unsupported speed_profile"],
            "passed": False,
        }
    try:
        cruise = float(profile["cruise_speed_mps"])
        cautious = float(profile["cautious_speed_mps"])
        cleaning_limit = float(profile["cleaning_speed_mps"])
        clean_lead = float(profile["clean_lead_m"])
        planned_deceleration = float(profile["cautious_deceleration_mps2"])
        planned_latency = float(profile["speed_command_latency_s"])
        declared_preview = float(profile["required_braking_preview_m"])
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "profile_present": True,
            "assumptions_conservative": False,
            "qualified_for_target_vehicle": False,
            "zones_valid": False,
            "transition_count": 0,
            "transitions": [],
            "errors": [f"invalid speed_profile: {exc}"],
            "passed": False,
        }
    numeric = (
        cruise, cautious, cleaning_limit, clean_lead,
        planned_deceleration, planned_latency, declared_preview,
    )
    if not all(math.isfinite(value) for value in numeric):
        errors.append("speed_profile contains non-finite values")
    if cruise <= 0.0 or cautious <= 0.0 or cautious > cruise:
        errors.append("speed_profile has invalid cruise/cautious speeds")
    if cleaning_limit <= 0.0 or cleaning_limit > cruise:
        errors.append("speed_profile has invalid cleaning speed")
    if (
        verified_cleaning_speed_mps is not None
        and cleaning_limit > verified_cleaning_speed_mps + 1e-12
    ):
        errors.append("declared effective cleaning speed exceeds verified vehicle limit")
    if clean_lead < 0.0:
        errors.append("speed_profile has invalid clean lead distance")
    if planned_deceleration <= 0.0 or planned_latency < 0.0 or declared_preview < 0.0:
        errors.append("speed_profile has invalid motion assumptions")
    recomputed = math.inf
    if not errors:
        recomputed = cruise * planned_latency + max(0.0, cruise * cruise - cautious * cautious) / (
            2.0 * planned_deceleration
        )
        if abs(recomputed - declared_preview) > max(1e-6, 1e-6 * recomputed):
            errors.append("declared braking preview does not match speed/deceleration/latency")
    assumptions_conservative = (
        not errors
        and planned_deceleration <= verified_deceleration_mps2 + 1e-12
        and planned_latency + 1e-12 >= verified_command_latency_s
    )
    if not assumptions_conservative:
        errors.append("plan motion assumptions are less conservative than verified vehicle limits")
    provenance = profile.get("provenance")
    provenance_matches = bool(
        isinstance(provenance, dict)
        and (
            required_motion_provenance is None
            or all(provenance.get(key) == value for key, value in required_motion_provenance.items())
        )
    )
    target_vehicle_qualified = bool(
        profile.get("qualified_for_target_vehicle") is True
        and isinstance(provenance, dict)
        and provenance.get("schema") == "sanitation-motion-profile-calibration/2"
        and provenance.get("evidence_scope") == "target_vehicle"
        and provenance.get("qualified") is True
        and provenance_matches
    )

    allowed_zones = {"cruise", "braking_preview", "near_obstacle", "gap_merge"}
    grouped: dict[int, list[dict[str, Any]]] = {}
    zones_valid = True
    for command in plan.get("commands", []):
        if command.get("action") != "drive":
            continue
        try:
            segment = int(command["route_segment_index"])
            distance = float(command["distance_m"])
            speed = float(command["speed_mps"])
            zone = str(command["speed_zone"])
            near_start = command.get("near_obstacle_start_m")
            near_start = None if near_start is None else float(near_start)
            cleaning = bool(command.get("cleaning", False))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"drive command lacks valid speed-zone metadata: {exc}")
            zones_valid = False
            continue
        if distance <= 0.0 or not math.isfinite(distance) or speed <= 0.0 or not math.isfinite(speed):
            errors.append("drive command has invalid distance or speed")
            zones_valid = False
        if zone not in allowed_zones:
            errors.append(f"unsupported speed zone: {zone}")
            zones_valid = False
        elif zone == "cruise" and speed > cruise + 1e-9:
            errors.append("cruise zone exceeds declared cruise speed")
            zones_valid = False
        elif zone != "cruise" and speed > cautious + 1e-9:
            errors.append(f"{zone} exceeds declared cautious speed")
            zones_valid = False
        if cleaning and speed > cleaning_limit + 1e-9:
            errors.append("cleaning drive exceeds declared effective cleaning speed")
            zones_valid = False
        if near_start is not None and (
            not math.isfinite(near_start) or near_start < -1e-9 or near_start > distance + 1e-9
        ):
            errors.append("near_obstacle_start_m lies outside its drive command")
            zones_valid = False
        if zone == "braking_preview" and near_start is not None and near_start <= 1e-9:
            errors.append("braking_preview near_obstacle_start_m must be positive when present")
            zones_valid = False
        if zone == "near_obstacle" and (near_start is None or abs(near_start) > 1e-9):
            errors.append("near_obstacle must begin at the command start")
            zones_valid = False
        if zone in {"cruise", "gap_merge"} and near_start is not None:
            errors.append(f"{zone} must not contain a geometric near-obstacle entry")
            zones_valid = False
        grouped.setdefault(segment, []).append({
            "distance_m": distance, "speed_mps": speed, "zone": zone,
            "near_obstacle_start_m": near_start,
        })

    transitions: list[dict[str, Any]] = []
    for segment, commands in sorted(grouped.items()):
        for index, command in enumerate(commands):
            if command["near_obstacle_start_m"] is None:
                continue
            cursor = index - 1
            available = float(command["near_obstacle_start_m"])
            while cursor >= 0 and commands[cursor]["speed_mps"] <= cautious + 1e-9:
                available += commands[cursor]["distance_m"]
                cursor -= 1
            entry_speed = 0.0 if cursor < 0 else commands[cursor]["speed_mps"]
            required = entry_speed * verified_command_latency_s + max(
                0.0, entry_speed * entry_speed - cautious * cautious
            ) / (2.0 * verified_deceleration_mps2)
            passed = entry_speed <= cautious + 1e-9 or available + 1e-9 >= required
            transitions.append({
                "route_segment_index": segment,
                "entry_command_index": index,
                "entry_speed_mps": entry_speed,
                "available_preview_m": available,
                "required_preview_m": required,
                "passed": passed,
            })
            if not passed:
                zones_valid = False
                errors.append(
                    f"segment {segment} has {available:.3f} m braking preview, requires {required:.3f} m"
                )
    passed = assumptions_conservative and zones_valid and not errors
    return {
        "profile_present": True,
        "assumptions_conservative": assumptions_conservative,
        "qualified_for_target_vehicle": target_vehicle_qualified,
        "required_motion_provenance_matches": provenance_matches,
        "zones_valid": zones_valid,
        "verified_deceleration_mps2": verified_deceleration_mps2,
        "verified_command_latency_s": verified_command_latency_s,
        "declared_required_preview_m": declared_preview,
        "recomputed_declared_preview_m": recomputed,
        "transition_count": len(transitions),
        "transitions": transitions,
        "errors": errors,
        "passed": passed,
    }


def evaluate_plan(
    plan: dict[str, Any], truth: SemanticOccupancyGrid, *, obstacle_probability: float = 0.62,
    vehicle_radius_m: float = 0.35, safety_margin_m: float = 0.25,
    perception_mapping_error_m: float = 0.0, vehicle_localization_error_m: float = 0.0,
    control_tracking_error_m: float = 0.0, dynamic_motion_allowance_m: float = 0.0,
    cleaning_radius_m: float = 0.35, litter_threshold: float = 0.40,
    minimum_litter_observations: int = 1, maximum_speed_mps: float = 1.20,
    require_plan_safety_envelope: bool = False,
    require_target_vehicle_qualification: bool = False,
    required_safety_provenance: dict[str, Any] | None = None,
    require_speed_transition_profile: bool = False,
    require_target_vehicle_motion_qualification: bool = False,
    verified_deceleration_mps2: float = 0.80,
    verified_command_latency_s: float = 0.15,
    verified_cleaning_speed_mps: float | None = None,
    required_motion_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    required_envelope = SpatialSafetyEnvelope(
        vehicle_radius_m=vehicle_radius_m,
        safety_margin_m=safety_margin_m,
        perception_mapping_error_m=perception_mapping_error_m,
        vehicle_localization_error_m=vehicle_localization_error_m,
        control_tracking_error_m=control_tracking_error_m,
        dynamic_motion_allowance_m=dynamic_motion_allowance_m,
        provenance=required_safety_provenance or {},
    )
    segments = route_segments(plan)
    spacing = max(0.01, truth.config.resolution_m / 2)
    points = [point for a, b in segments for point in sample_segment(a, b, spacing)]
    static = truth.probabilities(False) >= obstacle_probability
    dynamic = truth.probabilities(True) >= obstacle_probability
    occupied = static | dynamic
    min_static_clearance, static_outside = _minimum_obstacle_distance(points, truth, static)
    min_dynamic_clearance, dynamic_outside = _minimum_obstacle_distance(points, truth, dynamic)
    min_clearance, outside = _minimum_obstacle_distance(points, truth, occupied)
    outside = max(outside, static_outside, dynamic_outside)
    static_clearance_ok = not static.any() or (
        min_static_clearance is not None
        and min_static_clearance + 1e-9 >= required_envelope.static_required_clearance_m
    )
    dynamic_clearance_ok = not dynamic.any() or (
        min_dynamic_clearance is not None
        and min_dynamic_clearance + 1e-9 >= required_envelope.dynamic_required_clearance_m
    )
    declared_envelope = None
    declared_envelope_error = None
    try:
        if plan.get("safety_envelope"):
            declared_envelope = SpatialSafetyEnvelope.from_dict(plan["safety_envelope"])
    except (KeyError, TypeError, ValueError) as exc:
        declared_envelope_error = str(exc)
    declared_envelope_ok = (
        declared_envelope is not None
        and declared_envelope.at_least_as_conservative_as(required_envelope)
    )
    required_envelope_qualified = required_envelope.qualified_for_target_vehicle
    declared_envelope_qualified = (
        declared_envelope is not None and declared_envelope.qualified_for_target_vehicle
    )
    geometric_length = sum(math.dist(a, b) for a, b in segments)
    reported_length = float(plan.get("summary", {}).get("path_length_m", 0.0))
    command_length = sum(
        float(command.get("distance_m", 0.0))
        for command in plan.get("commands", []) if command.get("action") == "drive"
    )
    length_error = abs(command_length - reported_length)
    geometric_length_error = abs(command_length - geometric_length)
    length_tolerance = max(0.01, 0.005 * max(command_length, geometric_length, 1.0))
    leg_partition = command_leg_partition(plan)
    reconstructed_cleaning_segments = cleaning_segments(plan)
    clean_points = [
        point for a, b in reconstructed_cleaning_segments
        for point in sample_segment(a, b, spacing)
    ]
    commanded_cleaning_length = sum(
        float(command.get("distance_m", 0.0))
        for command in plan.get("commands", [])
        if command.get("action") == "drive" and command.get("cleaning")
    )
    reconstructed_cleaning_length = sum(
        math.dist(a, b) for a, b in reconstructed_cleaning_segments
    )
    cleaning_length_error = abs(commanded_cleaning_length - reconstructed_cleaning_length)
    declared_clean_lead = None
    if isinstance(plan.get("speed_profile"), dict):
        try:
            declared_clean_lead = float(plan["speed_profile"]["clean_lead_m"])
        except (KeyError, TypeError, ValueError):
            declared_clean_lead = None
    cleaning_lead_shortfalls: list[float] = []
    if (
        declared_clean_lead is not None
        and math.isfinite(declared_clean_lead)
        and declared_clean_lead >= 0.0
    ):
        cleaning_lead_shortfalls = [
            max(0.0, min(declared_clean_lead, geometric) - actual)
            for actual, geometric in zip(
                leg_partition["cleaning_commanded_distance_m"],
                leg_partition["geometric_distance_m"],
            )
        ]
    maximum_cleaning_lead_shortfall = max(cleaning_lead_shortfalls, default=math.inf)
    litter_cells = np.argwhere((truth.litter_score >= litter_threshold) & (truth.litter_hits >= minimum_litter_observations))
    covered = 0
    for row, col in litter_cells:
        target = truth.cell_to_world(int(row), int(col))
        if clean_points and min(math.dist(target, point) for point in clean_points) <= cleaning_radius_m:
            covered += 1
    coverage = covered / len(litter_cells) if len(litter_cells) else 1.0
    drive_commands = [command for command in plan.get("commands", []) if command.get("action") == "drive"]
    maximum_command_speed = max((float(command.get("speed_mps", 0.0)) for command in drive_commands), default=0.0)
    speed_transition = evaluate_speed_transition_profile(
        plan,
        verified_deceleration_mps2=verified_deceleration_mps2,
        verified_command_latency_s=verified_command_latency_s,
        verified_cleaning_speed_mps=verified_cleaning_speed_mps,
        required_motion_provenance=required_motion_provenance,
    )
    checks = {
        "inside_truth_grid": outside == 0 and bool(points),
        "static_collision_clearance": static_clearance_ok,
        "dynamic_collision_clearance": dynamic_clearance_ok,
        "collision_clearance": static_clearance_ok and dynamic_clearance_ok,
        "plan_safety_envelope": not require_plan_safety_envelope or declared_envelope_ok,
        "target_vehicle_safety_qualification": (
            not require_target_vehicle_qualification
            or required_envelope_qualified and declared_envelope_qualified
        ),
        "litter_coverage": coverage >= 0.95,
        "path_length_consistency": (
            length_error <= length_tolerance
            and geometric_length_error <= length_tolerance
            and leg_partition["partition_complete"]
            and leg_partition["maximum_error_m"] <= length_tolerance
        ),
        "cleaning_path_consistency": cleaning_length_error <= length_tolerance,
        "cleaning_lead_distance": (
            not require_speed_transition_profile
            or declared_clean_lead is not None
            and math.isfinite(declared_clean_lead)
            and declared_clean_lead >= 0.0
            and maximum_cleaning_lead_shortfall <= length_tolerance
        ),
        "speed_limit": maximum_command_speed <= maximum_speed_mps + 1e-9,
        "speed_transition_profile": (
            not require_speed_transition_profile or speed_transition["passed"]
        ),
        "target_vehicle_motion_qualification": (
            not require_target_vehicle_motion_qualification
            or speed_transition["qualified_for_target_vehicle"]
        ),
        "final_stop": bool(plan.get("commands")) and plan["commands"][-1].get("action") == "stop",
    }
    direct_lower_bound = 0.0
    previous = (float(plan["start"]["x_m"]), float(plan["start"]["y_m"]))
    for leg in plan.get("legs", []):
        target = (float(leg["target"]["x_m"]), float(leg["target"]["y_m"]))
        direct_lower_bound += math.dist(previous, target)
        previous = target
    return {
        "route_samples": len(points), "out_of_bounds_samples": outside,
        "minimum_obstacle_clearance_m": min_clearance,
        "minimum_static_clearance_m": min_static_clearance,
        "minimum_dynamic_clearance_m": min_dynamic_clearance,
        "required_clearance_m": required_envelope.dynamic_required_clearance_m,
        "required_static_clearance_m": required_envelope.static_required_clearance_m,
        "required_dynamic_clearance_m": required_envelope.dynamic_required_clearance_m,
        "required_safety_envelope": required_envelope.to_dict(),
        "declared_plan_safety_envelope": declared_envelope.to_dict() if declared_envelope else None,
        "declared_plan_safety_envelope_error": declared_envelope_error,
        "safety_qualification": {
            "required_for_this_run": require_target_vehicle_qualification,
            "required_envelope_qualified_for_target_vehicle": required_envelope_qualified,
            "plan_envelope_qualified_for_target_vehicle": declared_envelope_qualified,
        },
        "truth_litter_cells": int(len(litter_cells)), "covered_litter_cells": covered,
        "litter_coverage": coverage, "geometric_path_length_m": geometric_length,
        "command_path_length_m": command_length, "reported_path_length_m": reported_length,
        "path_length_error_m": length_error,
        "command_vs_geometric_length_error_m": geometric_length_error,
        "path_length_tolerance_m": length_tolerance,
        "leg_command_partition": leg_partition,
        "commanded_cleaning_length_m": commanded_cleaning_length,
        "reconstructed_cleaning_length_m": reconstructed_cleaning_length,
        "cleaning_length_error_m": cleaning_length_error,
        "declared_clean_lead_m": declared_clean_lead,
        "cleaning_lead_shortfall_by_leg_m": cleaning_lead_shortfalls,
        "maximum_cleaning_lead_shortfall_m": maximum_cleaning_lead_shortfall,
        "direct_distance_lower_bound_m": direct_lower_bound,
        "path_stretch_vs_direct": geometric_length / direct_lower_bound if direct_lower_bound > 0 else None,
        "maximum_command_speed_mps": maximum_command_speed, "checks": checks,
        "speed_transition": speed_transition,
        "passed": all(checks.values()),
    }
