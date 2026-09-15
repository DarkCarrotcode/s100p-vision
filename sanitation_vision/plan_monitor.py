from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Mapping

import numpy as np

from .geometry import Pose2D
from .map_evaluation import distance_to_mask
from .mapping import SemanticOccupancyGrid
from .mcu import McuExecutionTracker, decode_ack, encode_preempt_stop
from .planning import EnergyAwarePlanner, PlannerConfig, RoutePlan
from .safety import SpatialSafetyEnvelope


@dataclass(frozen=True)
class PlanValidityConfig:
    obstacle_probability: float = 0.62
    vehicle_radius_m: float = 0.35
    safety_margin_m: float = 0.25
    perception_mapping_error_m: float = 0.0
    vehicle_localization_error_m: float = 0.0
    control_tracking_error_m: float = 0.0
    dynamic_motion_allowance_m: float = 0.0
    safety_provenance: Mapping[str, Any] | None = None
    require_target_vehicle_qualification: bool = False
    require_target_vehicle_motion_qualification: bool = False
    maximum_plan_age_s: float = 5.0
    maximum_map_age_s: float = 0.50
    maximum_path_deviation_m: float = 0.50
    minimum_unreachable_replan_interval_s: float = 2.0

    def safety_envelope(self) -> SpatialSafetyEnvelope:
        return SpatialSafetyEnvelope(
            vehicle_radius_m=self.vehicle_radius_m,
            safety_margin_m=self.safety_margin_m,
            perception_mapping_error_m=self.perception_mapping_error_m,
            vehicle_localization_error_m=self.vehicle_localization_error_m,
            control_tracking_error_m=self.control_tracking_error_m,
            dynamic_motion_allowance_m=self.dynamic_motion_allowance_m,
            provenance=self.safety_provenance or {},
        )


@dataclass(frozen=True)
class PlanAssessment:
    valid: bool
    action: str
    reasons: tuple[str, ...]
    checks: dict[str, bool]
    plan_id: str
    source_map_revision: int
    current_map_revision: int
    source_map_lineage_id: str
    current_map_lineage_id: str
    plan_age_s: float
    map_age_s: float
    remaining_targets: int
    remaining_route_length_m: float
    path_deviation_m: float | None
    maximum_allowed_path_deviation_m: float
    minimum_static_clearance_m: float | None
    minimum_dynamic_clearance_m: float | None
    required_static_clearance_m: float
    required_dynamic_clearance_m: float
    active_safety_envelope: dict[str, Any]
    plan_safety_envelope: dict[str, Any] | None
    plan_safety_envelope_error: str | None
    plan_speed_profile: dict[str, Any] | None
    target_vehicle_motion_qualified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def remaining_route_points(plan: RoutePlan, reached_target_ids: Iterable[int]) -> list[tuple[float, float]]:
    reached = {int(value) for value in reached_target_ids}
    points: list[tuple[float, float]] = []
    for leg in plan.legs:
        if leg.target.target_id in reached:
            continue
        for point in leg.waypoints_xy_m:
            normalized = (float(point[0]), float(point[1]))
            if not points or math.dist(points[-1], normalized) > 1e-9:
                points.append(normalized)
    return points


def trim_route_to_pose(
    points: list[tuple[float, float]], pose_xy: tuple[float, float]
) -> tuple[list[tuple[float, float]], float | None]:
    if not points:
        return [], None
    if len(points) == 1:
        return [points[0]], math.dist(points[0], pose_xy)
    best_distance = math.inf
    best_index = 0
    best_projection = points[0]
    px, py = pose_xy
    for index, (a, b) in enumerate(zip(points, points[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        squared = dx * dx + dy * dy
        fraction = 0.0 if squared <= 1e-15 else min(1.0, max(0.0, ((px - a[0]) * dx + (py - a[1]) * dy) / squared))
        projection = (a[0] + fraction * dx, a[1] + fraction * dy)
        distance = math.dist(projection, pose_xy)
        if distance < best_distance:
            best_distance = distance
            best_index = index
            best_projection = projection
    trimmed = [best_projection]
    for point in points[best_index + 1 :]:
        if math.dist(trimmed[-1], point) > 1e-9:
            trimmed.append(point)
    return trimmed, best_distance


def sample_route(points: list[tuple[float, float]], spacing_m: float) -> tuple[list[tuple[float, float]], float]:
    if spacing_m <= 0.0:
        raise ValueError("spacing_m must be positive")
    if not points:
        return [], 0.0
    samples = [points[0]]
    length = 0.0
    for a, b in zip(points, points[1:]):
        segment = math.dist(a, b)
        length += segment
        steps = max(1, int(math.ceil(segment / spacing_m)))
        samples.extend(
            (a[0] + (b[0] - a[0]) * index / steps, a[1] + (b[1] - a[1]) * index / steps)
            for index in range(1, steps + 1)
        )
    return samples, length


def route_clearance(
    grid: SemanticOccupancyGrid,
    samples: list[tuple[float, float]],
    occupied: np.ndarray,
) -> tuple[float | None, bool]:
    if not samples:
        return None, True
    cells = [grid.world_to_cell(x, y) for x, y in samples]
    if any(cell is None for cell in cells):
        return None, False
    if not np.any(occupied):
        return None, True
    distances = distance_to_mask(occupied)
    half_diagonal_m = grid.config.resolution_m * math.sqrt(2.0) / 2.0
    minimum = min(
        float(distances[row, col]) * grid.config.resolution_m - half_diagonal_m
        for row, col in cells if row is not None and col is not None
    )
    return max(0.0, minimum), True


def assess_plan(
    plan: RoutePlan,
    grid: SemanticOccupancyGrid,
    pose: Pose2D,
    *,
    now_s: float,
    plan_created_s: float,
    last_map_update_s: float,
    reached_target_ids: Iterable[int] = (),
    config: PlanValidityConfig | None = None,
) -> PlanAssessment:
    config = config or PlanValidityConfig()
    required_envelope = config.safety_envelope()
    if now_s < plan_created_s or now_s < last_map_update_s:
        raise ValueError("now_s must not precede plan/map timestamps")
    reached = {int(value) for value in reached_target_ids}
    remaining_legs = [leg for leg in plan.legs if leg.target.target_id not in reached]
    route = remaining_route_points(plan, reached)
    trimmed, deviation = trim_route_to_pose(route, (pose.x_m, pose.y_m))
    samples, route_length = sample_route(trimmed, grid.config.resolution_m / 2.0)
    clearance_samples = [(pose.x_m, pose.y_m), *samples]
    static = grid.probabilities(False) >= config.obstacle_probability
    dynamic = grid.probabilities(True) >= config.obstacle_probability
    static_clearance, route_inside_static = route_clearance(grid, clearance_samples, static)
    dynamic_clearance, route_inside_dynamic = route_clearance(grid, clearance_samples, dynamic)
    plan_envelope = None
    plan_envelope_error = None
    try:
        if plan.safety_envelope:
            plan_envelope = SpatialSafetyEnvelope.from_dict(plan.safety_envelope)
    except (KeyError, TypeError, ValueError) as exc:
        plan_envelope_error = str(exc)
    envelope_compatible = (
        plan_envelope is not None
        and plan_envelope.at_least_as_conservative_as(required_envelope)
    )
    speed_profile = plan.speed_profile if isinstance(plan.speed_profile, dict) else None
    motion_qualified = bool(
        speed_profile
        and speed_profile.get("qualified_for_target_vehicle") is True
        and isinstance(speed_profile.get("provenance"), dict)
        and speed_profile["provenance"].get("schema") == "sanitation-motion-profile-calibration/2"
        and speed_profile["provenance"].get("evidence_scope") == "target_vehicle"
        and speed_profile["provenance"].get("qualified") is True
    )
    maximum_allowed_deviation = config.maximum_path_deviation_m
    if required_envelope.control_tracking_error_m > 0.0:
        maximum_allowed_deviation = min(
            maximum_allowed_deviation,
            required_envelope.control_tracking_error_m,
        )
    plan_age = now_s - plan_created_s
    map_age = now_s - last_map_update_s
    is_stationary_plan = not remaining_legs
    checks = {
        "plan_id_present": bool(plan.plan_id),
        "obstacle_probability_compatible": (
            is_stationary_plan
            or math.isfinite(config.obstacle_probability)
            and 0.0 < config.obstacle_probability < 1.0
            and grid.config.occupied_probability > config.obstacle_probability
        ),
        "plan_fresh": is_stationary_plan or plan_age <= config.maximum_plan_age_s,
        "map_fresh": is_stationary_plan or map_age <= config.maximum_map_age_s,
        "source_map_revision_not_future": plan.source_map_revision <= grid.revision,
        "source_map_lineage_matches": plan.source_map_lineage_id == grid.lineage_id,
        "pose_inside_map": grid.world_to_cell(pose.x_m, pose.y_m) is not None,
        "remaining_route_present": is_stationary_plan or len(trimmed) >= 2,
        "remaining_route_inside_map": is_stationary_plan or (route_inside_static and route_inside_dynamic),
        "safety_envelope_compatible": is_stationary_plan or envelope_compatible,
        "safety_envelope_qualified": (
            is_stationary_plan
            or not config.require_target_vehicle_qualification
            or required_envelope.qualified_for_target_vehicle
            and plan_envelope is not None
            and plan_envelope.qualified_for_target_vehicle
        ),
        "motion_profile_qualified": (
            is_stationary_plan
            or not config.require_target_vehicle_motion_qualification
            or motion_qualified
        ),
        "path_deviation": is_stationary_plan or (deviation is not None and deviation <= maximum_allowed_deviation),
        "static_clearance": is_stationary_plan or not np.any(static) or static_clearance is not None and static_clearance >= required_envelope.static_required_clearance_m,
        "dynamic_clearance": is_stationary_plan or not np.any(dynamic) or dynamic_clearance is not None and dynamic_clearance >= required_envelope.dynamic_required_clearance_m,
    }
    reasons = tuple(name for name, passed in checks.items() if not passed)
    valid = all(checks.values())
    action = "hold_stop" if is_stationary_plan and valid else "continue"
    if not valid:
        action = "preempt_stop_replan"
    return PlanAssessment(
        valid=valid,
        action=action,
        reasons=reasons,
        checks=checks,
        plan_id=plan.plan_id,
        source_map_revision=plan.source_map_revision,
        current_map_revision=grid.revision,
        source_map_lineage_id=plan.source_map_lineage_id,
        current_map_lineage_id=grid.lineage_id,
        plan_age_s=plan_age,
        map_age_s=map_age,
        remaining_targets=len(remaining_legs),
        remaining_route_length_m=route_length,
        path_deviation_m=deviation,
        maximum_allowed_path_deviation_m=maximum_allowed_deviation,
        minimum_static_clearance_m=static_clearance,
        minimum_dynamic_clearance_m=dynamic_clearance,
        required_static_clearance_m=required_envelope.static_required_clearance_m,
        required_dynamic_clearance_m=required_envelope.dynamic_required_clearance_m,
        active_safety_envelope=required_envelope.to_dict(),
        plan_safety_envelope=plan_envelope.to_dict() if plan_envelope else None,
        plan_safety_envelope_error=plan_envelope_error,
        plan_speed_profile=speed_profile,
        target_vehicle_motion_qualified=motion_qualified,
    )


class RollingPlanSupervisor:
    """Host-side plan lifecycle with ACK-gated safety and batch continuation."""

    def __init__(self, validity_config: PlanValidityConfig | None = None):
        self.validity_config = validity_config or PlanValidityConfig()
        if (
            not math.isfinite(
                self.validity_config.minimum_unreachable_replan_interval_s
            )
            or self.validity_config.minimum_unreachable_replan_interval_s < 0.0
        ):
            raise ValueError(
                "minimum_unreachable_replan_interval_s must be nonnegative and finite"
            )
        self.state = "IDLE"
        self.plan: RoutePlan | None = None
        self.plan_created_s: float | None = None
        self.reached_target_ids: set[int] = set()
        self.last_assessment: PlanAssessment | None = None
        self.execution_tracker: McuExecutionTracker | None = None
        self.replan_reason: str | None = None

    def arm(self, plan: RoutePlan, now_s: float) -> None:
        if self.state == "STOP_PENDING":
            raise RuntimeError("cannot arm a new plan before preempt stop ACK")
        self.plan = plan
        self.plan_created_s = float(now_s)
        self.reached_target_ids.clear()
        self.last_assessment = None
        self.execution_tracker = McuExecutionTracker(plan.to_dict())
        self.replan_reason = None
        self.state = "EXECUTING" if plan.legs else "HOLDING_STOP"

    def mark_target_reached(self, target_id: int) -> None:
        if self.plan is None or target_id not in {leg.target.target_id for leg in self.plan.legs}:
            raise ValueError("target does not belong to active plan")
        self.reached_target_ids.add(int(target_id))

    def _pending_litter_cell_count(
        self,
        grid: SemanticOccupancyGrid,
    ) -> int | None:
        """Count post-ACK target evidence using criteria bound into this plan.

        Legacy plans without frozen selection criteria cannot prove mission
        completion.  Returning ``None`` keeps them stopped rather than silently
        applying whichever thresholds happen to be configured at runtime.
        """
        if self.plan is None:
            return None
        search = self.plan.route_search
        if search.get("schema") != "sanitation-route-search/2":
            return None
        try:
            threshold = float(search["litter_threshold"])
            minimum_observations = int(search["minimum_litter_observations"])
        except (KeyError, TypeError, ValueError):
            return None
        if (
            not math.isfinite(threshold)
            or threshold <= 0.0
            or minimum_observations < 1
        ):
            return None
        pending = (
            (grid.litter_score >= threshold)
            & (grid.litter_hits >= minimum_observations)
        )
        return int(np.count_nonzero(pending))

    def acknowledge_command(
        self,
        ack_frame: bytes,
        grid: SemanticOccupancyGrid,
    ) -> dict[str, Any]:
        """Advance one ordered MCU command and atomically commit clean checkpoints."""
        if self.plan is None or self.execution_tracker is None:
            raise RuntimeError("no active plan")
        ack = decode_ack(ack_frame)
        try:
            target_ids = self.execution_tracker.accept(ack)
        except RuntimeError:
            self.state = "STOP_PENDING"
            raise
        committed: list[dict] = []
        if target_ids:
            planner = EnergyAwarePlanner(
                grid,
                PlannerConfig(cleaning_radius_m=self.plan.cleaning_radius_m),
            )
            for target_id in target_ids:
                committed.extend(
                    planner.apply_cleaning_feedback(
                        self.plan,
                        [target_id],
                        commit_id=(
                            f"{self.plan.plan_id}:command:{ack.command_id}"
                        ),
                    )
                )
                self.mark_target_reached(target_id)
        batch_complete = (
            self.execution_tracker.index
            == len(self.execution_tracker.hardware_commands)
            and ack.action == "stop"
        )
        pending_litter_cell_count = (
            self._pending_litter_cell_count(grid) if batch_complete else None
        )
        if batch_complete:
            # ``maximum_targets`` deliberately bounds one planning problem, not
            # the whole mission.  A completed final stop is already a positive
            # proof that the MCU is stationary, so an additional out-of-band
            # preempt/ACK handshake would be redundant.  Surface an immediate
            # replan requirement while the deferred map evidence is still
            # present; the caller can then plan the next bounded batch from the
            # latest pose and grid.
            if self.plan.deferred_targets:
                self.state = "REPLAN_REQUIRED"
                self.replan_reason = "deferred_targets_after_completed_stop"
            elif (
                not self.plan.unreachable_target_ids
                and pending_litter_cell_count is not None
                and pending_litter_cell_count > 0
            ):
                self.state = "REPLAN_REQUIRED"
                self.replan_reason = "new_or_residual_litter_after_completed_stop"
            else:
                self.state = "HOLDING_STOP"
                self.replan_reason = None
        mission_complete = bool(
            batch_complete
            and not self.plan.deferred_targets
            and not self.plan.unreachable_target_ids
            and pending_litter_cell_count == 0
        )
        return {
            "state": self.state,
            "ack": asdict(ack),
            "authorized_target_ids": target_ids,
            "committed": committed,
            "map_revision": grid.revision,
            "batch_complete": batch_complete,
            "mission_complete": mission_complete,
            "replan_reason": self.replan_reason,
            "deferred_target_count": len(self.plan.deferred_targets),
            "unreachable_target_count": len(self.plan.unreachable_target_ids),
            "pending_litter_cell_count": pending_litter_cell_count,
        }

    def observe(
        self,
        grid: SemanticOccupancyGrid,
        pose: Pose2D,
        *,
        now_s: float,
        last_map_update_s: float,
    ) -> dict[str, Any]:
        if self.plan is None or self.plan_created_s is None:
            raise RuntimeError("no active plan")
        assessment = assess_plan(
            self.plan,
            grid,
            pose,
            now_s=now_s,
            plan_created_s=self.plan_created_s,
            last_map_update_s=last_map_update_s,
            reached_target_ids=self.reached_target_ids,
            config=self.validity_config,
        )
        self.last_assessment = assessment
        event: dict[str, Any] = {"state": self.state, "assessment": assessment.to_dict()}
        stopped_unreachable_retry = bool(
            self.state == "HOLDING_STOP"
            and self.plan.unreachable_target_ids
            and grid.revision > self.plan.source_map_revision
            and now_s - self.plan_created_s
            >= self.validity_config.minimum_unreachable_replan_interval_s
            and now_s - last_map_update_s
            <= self.validity_config.maximum_map_age_s
            and grid.world_to_cell(pose.x_m, pose.y_m) is not None
        )
        if stopped_unreachable_retry:
            # The vehicle is already stationary after a completed normal STOP,
            # so no out-of-band preempt handshake is necessary.  A fresh map
            # revision may have removed a temporary blocker; retry at a bounded
            # cadence instead of either idling forever or replanning every frame.
            self.state = "REPLAN_REQUIRED"
            self.replan_reason = "unreachable_targets_after_fresh_map_update"
            event["state"] = self.state
            event["replan_reason"] = self.replan_reason
            event["policy"] = (
                "Vehicle is already stopped; replan from the fresh map and pose "
                "without sending a redundant preempt STOP."
            )
            return event
        if not assessment.valid:
            self.state = "STOP_PENDING"
            event["state"] = self.state
            event["preempt_stop_hex"] = encode_preempt_stop(self.plan.plan_id, command_id=0xFFFFFFFF).hex()
            event["policy"] = "Do not transmit any replacement motion command until this preempt stop is ACKed."
        elif assessment.action == "hold_stop":
            self.state = "HOLDING_STOP"
            event["state"] = self.state
        return event

    def observe_runtime_safety(
        self,
        *,
        motion_authorized: bool,
        reasons: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Bridge camera/inference freshness into the same ACK-gated stop path.

        A recovered perception heartbeat never resumes an old route automatically:
        once a runtime fault requests preemption, the MCU stop must be acknowledged
        and a replacement route must be generated from fresh state.
        """
        normalized = tuple(dict.fromkeys(str(reason) for reason in reasons if str(reason)))
        if motion_authorized:
            return {
                "state": self.state,
                "source": "runtime_safety",
                "motion_authorized": True,
                "reasons": [],
            }
        if not normalized:
            raise ValueError("unauthorized motion requires at least one runtime safety reason")
        event: dict[str, Any] = {
            "state": self.state,
            "source": "runtime_safety",
            "motion_authorized": False,
            "reasons": list(normalized),
        }
        if self.plan is None or self.state in {"IDLE", "HOLDING_STOP", "REPLAN_REQUIRED"}:
            event["policy"] = "Motion is already unavailable; keep the vehicle stopped."
            return event
        if self.state == "EXECUTING":
            self.state = "STOP_PENDING"
        if self.state == "STOP_PENDING":
            event["state"] = self.state
            event["preempt_stop_hex"] = encode_preempt_stop(
                self.plan.plan_id, command_id=0xFFFFFFFF
            ).hex()
            event["policy"] = (
                "Do not resume the old route. Wait for this preempt stop ACK, then replan "
                "from fresh camera, obstacle and pose state."
            )
        return event

    def acknowledge_preempt_stop_development(self, plan_id: str) -> None:
        """Development-only shortcut for simulations without an MCU byte stream."""
        if self.state != "STOP_PENDING" or self.plan is None:
            raise RuntimeError("no preempt stop is awaiting acknowledgement")
        if plan_id != self.plan.plan_id:
            raise ValueError("preempt stop ACK belongs to another plan")
        self.state = "REPLAN_REQUIRED"
        self.replan_reason = "development_preempt_stop_acknowledged"

    def acknowledge_preempt_stop(self, ack_frame: bytes) -> None:
        """Accept only a CRC-protected MCU completion for the out-of-band stop."""
        if self.state != "STOP_PENDING" or self.plan is None:
            raise RuntimeError("no preempt stop is awaiting acknowledgement")
        ack = decode_ack(ack_frame)
        if ack.plan_tag != int(self.plan.plan_id, 16):
            raise ValueError("preempt stop ACK belongs to another plan")
        if (
            ack.command_id != 0xFFFFFFFF
            or ack.action != "stop"
            or ack.status != "completed"
            or not ack.preempt
        ):
            raise ValueError("invalid preempt stop completion ACK")
        self.state = "REPLAN_REQUIRED"
        self.replan_reason = "preempt_stop_acknowledged"

    def replan(
        self,
        grid: SemanticOccupancyGrid,
        pose: Pose2D,
        *,
        now_s: float,
        planner_config: PlannerConfig | None = None,
    ) -> RoutePlan:
        if self.state != "REPLAN_REQUIRED":
            raise RuntimeError(
                "replacement plan requires either an acknowledged preempt stop "
                "or a completed batch with deferred targets"
            )
        replacement = EnergyAwarePlanner(grid, planner_config).plan(pose)
        self.arm(replacement, now_s)
        return replacement
