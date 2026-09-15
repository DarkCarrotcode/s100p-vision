from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

from .vendor_runtime.planning import RoutePlan


PRIMITIVE_PREVIEW_SCHEMA = "cleaner.route-controller-preview/1.0"
_HARDWARE_ACTIONS = {"turn", "drive", "set_cleaner", "stop"}
_SPEED_ZONES = {"cruise", "near_obstacle", "braking_preview", "gap_merge"}
_COMMON_FIELDS = {"id", "action", "requires_ack", "timeout_s"}
_ACTION_FIELDS = {
    "turn": _COMMON_FIELDS | {"angle_deg", "angular_speed_deg_s"},
    "drive": _COMMON_FIELDS
    | {
        "distance_m",
        "speed_mps",
        "cleaning",
        "speed_zone",
        "route_segment_index",
        "near_obstacle_start_m",
    },
    "set_cleaner": _COMMON_FIELDS | {"enabled"},
    "target_reached": _COMMON_FIELDS
    | {
        "target_id",
        "clean_score",
        "ack_after_command_id",
        "ack_after_action",
        "commit_eligible",
    },
    "stop": _COMMON_FIELDS,
}


def _finite_number(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def validate_controller_primitives(plan: RoutePlan) -> dict[str, Any]:
    """Validate planner primitives without encoding, sending, or executing them."""
    if not isinstance(plan, RoutePlan):
        raise TypeError("controller primitive preview requires a RoutePlan")
    plan.verify_plan_id()
    commands = plan.commands
    if not isinstance(commands, list) or not commands:
        raise ValueError("route plan must contain controller commands")
    ids = [command.get("id") for command in commands if isinstance(command, dict)]
    if len(ids) != len(commands) or ids != list(range(len(commands))):
        raise ValueError("controller command ids must be contiguous from zero")

    speed_profile = plan.speed_profile
    if not isinstance(speed_profile, dict):
        raise ValueError("route plan has no speed profile")
    cruise_speed = _finite_number(
        speed_profile.get("cruise_speed_mps"), "cruise speed"
    )
    cleaning_speed = _finite_number(
        speed_profile.get("cleaning_speed_mps"), "cleaning speed"
    )
    if cruise_speed <= 0.0 or cleaning_speed <= 0.0:
        raise ValueError("route speed profile must be positive")

    cleaner_enabled = False
    hardware_count = 0
    drive_count = 0
    cleaning_drive_count = 0
    target_count = 0
    last_segment = -1
    cleaning_drive_ids_since_checkpoint: set[int] = set()
    checkpoint_target_ids: list[int] = []
    for index, command in enumerate(commands):
        if not isinstance(command, dict):
            raise ValueError("every controller command must be an object")
        action = command.get("action")
        if action not in _ACTION_FIELDS:
            raise ValueError(f"unsupported controller primitive: {action!r}")
        if set(command) != _ACTION_FIELDS[action]:
            raise ValueError(f"{action} command fields do not match the strict schema")
        if command["id"] != index:
            raise ValueError("controller command id differs from list position")
        if type(command["requires_ack"]) is not bool:
            raise ValueError("requires_ack must be boolean")
        timeout = _finite_number(command["timeout_s"], f"{action} timeout")
        if timeout < 0.0:
            raise ValueError("controller timeout cannot be negative")
        if action in _HARDWARE_ACTIONS:
            hardware_count += 1
            if command["requires_ack"] is not True or timeout <= 0.0:
                raise ValueError("every hardware primitive needs a positive ACK timeout")
        elif command["requires_ack"] is not False or timeout != 0.0:
            raise ValueError("software checkpoints cannot require an MCU ACK or timeout")

        if action == "turn":
            angle = _finite_number(command["angle_deg"], "turn angle")
            angular_speed = _finite_number(
                command["angular_speed_deg_s"], "turn angular speed"
            )
            if not 2.0 <= abs(angle) <= 180.0 or angular_speed <= 0.0:
                raise ValueError("turn primitive has an invalid angle or angular speed")
        elif action == "drive":
            distance = _finite_number(command["distance_m"], "drive distance")
            speed = _finite_number(command["speed_mps"], "drive speed")
            if distance <= 0.0 or not 0.0 < speed <= cruise_speed + 1e-12:
                raise ValueError("drive primitive has an invalid distance or speed")
            if type(command["cleaning"]) is not bool:
                raise ValueError("drive cleaning state must be boolean")
            if command["cleaning"] is not cleaner_enabled:
                raise ValueError("drive cleaning flag differs from the cleaner actuator state")
            if cleaner_enabled and speed > cleaning_speed + 1e-12:
                raise ValueError("cleaning drive exceeds the cleaning speed profile")
            if command["speed_zone"] not in _SPEED_ZONES:
                raise ValueError("drive speed_zone is unknown")
            segment = command["route_segment_index"]
            if (
                not isinstance(segment, int)
                or isinstance(segment, bool)
                or segment < 0
                or segment < last_segment
                or segment > last_segment + 1
            ):
                raise ValueError("route segment indices must be ordered without gaps")
            last_segment = segment
            near_start = command["near_obstacle_start_m"]
            if near_start is not None:
                near_start_value = _finite_number(
                    near_start, "near-obstacle start distance"
                )
                if not 0.0 <= near_start_value <= distance + 1e-12:
                    raise ValueError("near-obstacle start lies outside the drive primitive")
            if command["speed_zone"] == "cruise" and near_start is not None:
                raise ValueError("cruise primitive cannot contain a near-obstacle start")
            drive_count += 1
            if cleaner_enabled:
                cleaning_drive_count += 1
                cleaning_drive_ids_since_checkpoint.add(index)
        elif action == "set_cleaner":
            enabled = command["enabled"]
            if type(enabled) is not bool or enabled is cleaner_enabled:
                raise ValueError("set_cleaner must be a boolean actuator state transition")
            cleaner_enabled = enabled
        elif action == "target_reached":
            target_id = command["target_id"]
            if (
                not isinstance(target_id, int)
                or isinstance(target_id, bool)
                or target_id < 0
                or target_id in checkpoint_target_ids
            ):
                raise ValueError("target checkpoint id must be unique and nonnegative")
            score = _finite_number(command["clean_score"], "target clean score")
            if score < 0.0:
                raise ValueError("target clean score cannot be negative")
            if command["commit_eligible"] is not True:
                raise ValueError("a route preview cannot count an uncleaned target as reached")
            if command["ack_after_action"] != "drive":
                raise ValueError("target checkpoint must depend on a drive ACK")
            ack_after = command["ack_after_command_id"]
            if ack_after not in cleaning_drive_ids_since_checkpoint:
                raise ValueError(
                    "target checkpoint is not bound to a cleaning drive in its route leg"
                )
            checkpoint_target_ids.append(target_id)
            cleaning_drive_ids_since_checkpoint.clear()
            target_count += 1
        elif action == "stop":
            if index != len(commands) - 1:
                raise ValueError("stop must be the final controller primitive")
            if cleaner_enabled:
                raise ValueError("cleaner must be disabled before the final stop")

    if commands[-1]["action"] != "stop":
        raise ValueError("route plan does not end in stop")
    leg_target_ids = [leg.target.target_id for leg in plan.legs]
    if checkpoint_target_ids != leg_target_ids:
        raise ValueError("target checkpoints differ from planned service legs")
    return {
        "commands": len(commands),
        "hardware_primitives": hardware_count,
        "software_checkpoints": target_count,
        "drive_primitives": drive_count,
        "cleaning_drive_primitives": cleaning_drive_count,
        "target_checkpoints": target_count,
        "final_action": "stop",
    }


def build_controller_primitive_preview(plan: RoutePlan) -> dict[str, Any]:
    validation = validate_controller_primitives(plan)
    full = plan.to_dict()
    full_hash = hashlib.sha256(
        json.dumps(full, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    speed_qualified = bool(
        isinstance(plan.speed_profile, dict)
        and plan.speed_profile.get("qualified_for_target_vehicle") is True
    )
    return {
        "schema": PRIMITIVE_PREVIEW_SCHEMA,
        "execute": False,
        "confirmed": False,
        "motion_authorized": False,
        "dispatch": None,
        "route_id": plan.plan_id,
        "plan_identity_schema": plan.plan_identity_schema,
        "full_plan_sha256": full_hash,
        "source_map_lineage_id": plan.source_map_lineage_id,
        "source_map_revision": plan.source_map_revision,
        "speed_profile_qualified_for_target_vehicle": speed_qualified,
        "validation": validation,
        "estimated": {
            "path_length_m": plan.path_length_m,
            "total_turn_deg": plan.total_turn_deg,
            "time_s": plan.estimated_time_s,
            "energy_wh": plan.estimated_energy_wh,
        },
        "primitives": copy.deepcopy(plan.commands),
        "execution_blockers": [
            "preview_only",
            "no_route_executor_or_mcu_ack_transport_is_activated",
            *([] if speed_qualified else ["target_vehicle_motion_profile_not_qualified"]),
        ],
    }


def build_follow_route_preview_request(plan: RoutePlan) -> dict[str, Any]:
    """Bind a validated primitive plan to existing follow_route/0x0103 as preview."""
    primitive_preview = build_controller_primitive_preview(plan)
    return {
        "request_id": f"vision-route-{plan.plan_id}",
        "execute": False,
        "confirmed": False,
        "plan": {
            "intent": "execute_plan",
            "actions": [{
                "action": "follow_route",
                "parameters": {"route_id": plan.plan_id, "repeats": 1},
            }],
            "requires_confirmation": True,
            "reply": f"预览执行视觉节能清扫路线 {plan.plan_id}",
        },
        "route_controller_preview": primitive_preview,
    }
