from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any

from .vendor_runtime.geometry import Pose2D
from .vendor_runtime.mapping import SemanticOccupancyGrid
from .vendor_runtime.planning import EnergyAwarePlanner, PlannerConfig, RoutePlan
from .speed_governor import SpeedGovernorDecision

from .protocol import FrameDetections
from .obstacle_footprint import ObstacleFootprintFrame
from .dynamic_tracking import DynamicObservation, DynamicObstacleTracker
from .targets import GarbageTarget, LocalizationEvidence, TargetPose


@dataclass(frozen=True)
class MappingPolicy:
    candidate_litter_classes: frozenset[str]
    static_obstacle_classes: frozenset[str]
    dynamic_obstacle_classes: frozenset[str]
    minimum_position_confidence: float = 0.70
    minimum_litter_promotion_score: float = 0.072
    minimum_litter_obstacle_clearance_m: float = 0.40
    promotion_obstacle_probability: float = 0.62
    maximum_event_age_ms: float = 250.0
    maximum_abs_ground_z_m: float = 0.50
    maximum_promoted_position_std_m: float = 0.25
    require_obstacle_footprints: bool = False

    def validate(self) -> None:
        role_sets = (
            self.candidate_litter_classes,
            self.static_obstacle_classes,
            self.dynamic_obstacle_classes,
        )
        if any(not isinstance(values, frozenset) for values in role_sets):
            raise ValueError("map class roles must be frozensets")
        if any(not name.strip() for values in role_sets for name in values):
            raise ValueError("map class role names must be non-empty")
        if (
            self.candidate_litter_classes & self.static_obstacle_classes
            or self.candidate_litter_classes & self.dynamic_obstacle_classes
            or self.static_obstacle_classes & self.dynamic_obstacle_classes
        ):
            raise ValueError("one class cannot have multiple map roles")
        if not math.isfinite(self.minimum_position_confidence) or not (
            0.0 <= self.minimum_position_confidence <= 1.0
        ):
            raise ValueError("minimum position confidence must be in [0, 1]")
        if not math.isfinite(self.minimum_litter_promotion_score) or not (
            0.0 <= self.minimum_litter_promotion_score <= 1.0
        ):
            raise ValueError("minimum litter promotion score must be in [0, 1]")
        if (
            not math.isfinite(self.minimum_litter_obstacle_clearance_m)
            or self.minimum_litter_obstacle_clearance_m < 0.0
        ):
            raise ValueError("minimum litter obstacle clearance must be nonnegative")
        if not math.isfinite(self.promotion_obstacle_probability) or not (
            0.0 < self.promotion_obstacle_probability < 1.0
        ):
            raise ValueError("promotion obstacle probability must be in (0, 1)")
        for value in (
            self.maximum_event_age_ms,
            self.maximum_abs_ground_z_m,
            self.maximum_promoted_position_std_m,
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("map policy limits must be finite and nonnegative")
        if type(self.require_obstacle_footprints) is not bool:
            raise ValueError("require_obstacle_footprints must be boolean")

    @classmethod
    def from_dict(cls, payload: Any) -> "MappingPolicy":
        if not isinstance(payload, dict):
            raise ValueError("map role policy must be an object")
        if payload.get("schema") != "cleaner.vision-map-class-roles/1.0":
            raise ValueError("unsupported map role policy schema")
        required = {
            "schema", "version", "candidate_litter_classes",
            "static_obstacle_classes", "dynamic_obstacle_classes", "policy",
        }
        optional = {
            "minimum_position_confidence", "maximum_event_age_ms",
            "maximum_abs_ground_z_m", "maximum_promoted_position_std_m",
            "require_obstacle_footprints", "minimum_litter_promotion_score",
            "minimum_litter_obstacle_clearance_m",
            "promotion_obstacle_probability",
        }
        if set(payload) - required - optional or required - set(payload):
            raise ValueError("map role policy fields are incomplete or unknown")
        for key in (
            "candidate_litter_classes", "static_obstacle_classes",
            "dynamic_obstacle_classes",
        ):
            if not isinstance(payload[key], list) or any(
                not isinstance(name, str) for name in payload[key]
            ):
                raise ValueError("map class roles must be string arrays")
        result = cls(
            candidate_litter_classes=frozenset(payload["candidate_litter_classes"]),
            static_obstacle_classes=frozenset(payload["static_obstacle_classes"]),
            dynamic_obstacle_classes=frozenset(payload["dynamic_obstacle_classes"]),
            minimum_position_confidence=float(
                payload.get("minimum_position_confidence", 0.70)
            ),
            minimum_litter_promotion_score=float(
                payload.get("minimum_litter_promotion_score", 0.072)
            ),
            minimum_litter_obstacle_clearance_m=float(
                payload.get("minimum_litter_obstacle_clearance_m", 0.40)
            ),
            promotion_obstacle_probability=float(
                payload.get("promotion_obstacle_probability", 0.62)
            ),
            maximum_event_age_ms=float(payload.get("maximum_event_age_ms", 250.0)),
            maximum_abs_ground_z_m=float(
                payload.get("maximum_abs_ground_z_m", 0.50)
            ),
            maximum_promoted_position_std_m=float(
                payload.get("maximum_promoted_position_std_m", 0.25)
            ),
            require_obstacle_footprints=payload.get("require_obstacle_footprints", False),
        )
        result.validate()
        return result


@dataclass(frozen=True)
class PromotionEvidence:
    target_id: str
    class_name: str
    model_sha256: str
    observation_capture_monotonic_ns: int
    verified_monotonic_ns: int
    x_m: float
    y_m: float
    position_method: str
    position_std_m: float
    traversable_surface: bool
    within_cleaner_capacity: bool
    hazard_clear: bool
    verification_source: str

    def validate(self) -> None:
        if not self.target_id.startswith("track-") or not self.class_name.strip():
            raise ValueError("promotion target identity is invalid")
        if len(self.model_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.model_sha256
        ):
            raise ValueError("promotion evidence requires a lowercase model SHA-256")
        if (
            not isinstance(self.observation_capture_monotonic_ns, int)
            or isinstance(self.observation_capture_monotonic_ns, bool)
            or not isinstance(self.verified_monotonic_ns, int)
            or isinstance(self.verified_monotonic_ns, bool)
            or self.observation_capture_monotonic_ns < 0
            or self.verified_monotonic_ns < self.observation_capture_monotonic_ns
        ):
            raise ValueError("promotion monotonic timestamps are invalid")
        if not all(math.isfinite(value) for value in (self.x_m, self.y_m)):
            raise ValueError("promotion map coordinates must be finite")
        if not self.position_method.strip() or self.position_method == "not_localized":
            raise ValueError("promotion requires real localization evidence")
        if not math.isfinite(self.position_std_m) or self.position_std_m < 0.0:
            raise ValueError("promotion position_std_m must be finite and nonnegative")
        gates = (
            self.traversable_surface,
            self.within_cleaner_capacity,
            self.hazard_clear,
        )
        if any(type(value) is not bool for value in gates) or not all(gates):
            raise ValueError("all promotion safety gates must be explicitly true")
        if not self.verification_source.strip():
            raise ValueError("promotion verification_source must be non-empty")


@dataclass(frozen=True)
class _CandidateState:
    target_id: str
    class_name: str
    score: float
    x_m: float
    y_m: float
    z_m: float
    position_method: str
    capture_monotonic_ns: int
    model_sha256: str


class VisionMapBridge:
    """Fuse only validated map-frame positions into semantic map layers."""

    def __init__(
        self,
        grid: SemanticOccupancyGrid,
        policy: MappingPolicy,
        *,
        dynamic_tracker: DynamicObstacleTracker | None = None,
    ) -> None:
        policy.validate()
        self.grid = grid
        self.policy = policy
        self._last_frame_seq = -1
        self._last_capture_ns = -1
        self._candidates: dict[tuple[str, str], _CandidateState] = {}
        self.dynamic_tracker = dynamic_tracker

    def _promotion_area_is_obstacle_clear(
        self, x_m: float, y_m: float, target_radius_m: float
    ) -> bool:
        """Check target clearance against static, dynamic and forecast occupancy.

        The half-cell diagonal makes the raster test conservative in continuous
        coordinates. A promotion circle extending outside the local map is
        rejected because the missing area is unknown, not free.
        """
        if not math.isfinite(target_radius_m) or target_radius_m <= 0.0:
            raise ValueError("promotion radius_m must be positive and finite")
        resolution = self.grid.config.resolution_m
        required = (
            target_radius_m
            + self.policy.minimum_litter_obstacle_clearance_m
            + resolution * math.sqrt(2.0) / 2.0
        )
        if (
            x_m - required < self.grid.config.origin_x_m
            or x_m + required > self.grid.config.origin_x_m + self.grid.config.width_m
            or y_m - required < self.grid.config.origin_y_m
            or y_m + required > self.grid.config.origin_y_m + self.grid.config.height_m
        ):
            return False
        center = self.grid.world_to_cell(x_m, y_m)
        if center is None:
            return False
        radius_cells = int(math.ceil(required / resolution))
        row0, col0 = center
        static = self.grid.probabilities(False)
        dynamic = self.grid.probabilities(True)
        threshold = self.policy.promotion_obstacle_probability
        for row in range(max(0, row0 - radius_cells), min(self.grid.rows, row0 + radius_cells + 1)):
            for col in range(max(0, col0 - radius_cells), min(self.grid.cols, col0 + radius_cells + 1)):
                cell_x, cell_y = self.grid.cell_to_world(row, col)
                if math.hypot(cell_x - x_m, cell_y - y_m) > required:
                    continue
                if static[row, col] >= threshold or dynamic[row, col] >= threshold:
                    return False
        return True

    def ingest(
        self,
        event: FrameDetections,
        *,
        now_monotonic_ns: int,
        allowed_classes: dict[int, str] | None = None,
        obstacle_footprints: ObstacleFootprintFrame | None = None,
    ) -> dict[str, Any]:
        event.validate(allowed_classes)
        return self._ingest_bound_events(
            (("single", event, obstacle_footprints),),
            now_monotonic_ns=now_monotonic_ns,
        )

    def ingest_multimodel(
        self,
        *,
        search_event: FrameDetections | None = None,
        obstacle_event: FrameDetections | None = None,
        leaf_event: FrameDetections | None = None,
        now_monotonic_ns: int,
        search_allowed_classes: dict[int, str] | None = None,
        obstacle_allowed_classes: dict[int, str] | None = None,
        leaf_allowed_classes: dict[int, str] | None = None,
        obstacle_footprints: ObstacleFootprintFrame | None = None,
    ) -> dict[str, Any]:
        """Commit two or more model events as one capture-frame transaction."""
        supplied = [
            ("search", search_event, search_allowed_classes, None),
            ("leaf", leaf_event, leaf_allowed_classes, None),
            ("obstacle", obstacle_event, obstacle_allowed_classes, obstacle_footprints),
        ]
        active = [row for row in supplied if row[1] is not None]
        if len(active) < 2:
            raise ValueError("multimodel map ingest requires at least two model events")
        for _role, event, allowed, _footprints in active:
            event.validate(allowed)
        anchor = active[0][1]
        common_anchor = (
            anchor.source, anchor.frame_id, anchor.frame_seq,
            anchor.capture_monotonic_ns, anchor.image,
        )
        if any((
            event.source, event.frame_id, event.frame_seq,
            event.capture_monotonic_ns, event.image,
        ) != common_anchor for _role, event, _allowed, _footprints in active):
            raise ValueError("multimodel map events must bind the exact same capture frame")
        for role, event, _allowed, _footprints in active:
            if role in {"search", "leaf"} and any(
                item.class_name not in self.policy.candidate_litter_classes
                for item in event.detections
            ):
                raise ValueError(
                    f"{role.upper()} event contains a class outside candidate-litter map roles"
                )
        obstacle_roles = (
            self.policy.static_obstacle_classes | self.policy.dynamic_obstacle_classes
        )
        if obstacle_event is not None and any(
            item.class_name not in obstacle_roles for item in obstacle_event.detections
        ):
            raise ValueError("OBSTACLE event contains a class outside obstacle map roles")
        report = self._ingest_bound_events(
            tuple((role, event, footprints) for role, event, _allowed, footprints in active),
            now_monotonic_ns=now_monotonic_ns,
        )
        report["schema"] = "cleaner.vision-multimodel-map-ingest/1.0"
        return report

    def _ingest_bound_events(
        self,
        bound_events: tuple[
            tuple[str, FrameDetections, ObstacleFootprintFrame | None], ...
        ],
        *,
        now_monotonic_ns: int,
    ) -> dict[str, Any]:
        if not bound_events:
            raise ValueError("map ingest needs at least one event")
        anchor = bound_events[0][1]
        anchor_key = (
            anchor.source, anchor.frame_id, anchor.frame_seq,
            anchor.capture_monotonic_ns, anchor.image,
        )
        if anchor.frame_seq <= self._last_frame_seq:
            raise ValueError("map bridge frame_seq must increase")
        if anchor.capture_monotonic_ns < self._last_capture_ns:
            raise ValueError("map bridge capture clock moved backwards")
        if (
            self.dynamic_tracker is not None
            and self._last_capture_ns >= 0
            and anchor.capture_monotonic_ns <= self._last_capture_ns
        ):
            raise ValueError("dynamic-map capture clock must strictly increase")
        if (
            not isinstance(now_monotonic_ns, int)
            or isinstance(now_monotonic_ns, bool)
            or any(now_monotonic_ns < event.publish_monotonic_ns for _, event, _ in bound_events)
        ):
            raise ValueError("map bridge now clock precedes publish time")
        lineage: dict[str, str] = {}
        prepared: list[tuple[FrameDetections, dict[str, Any]]] = []
        obstacle_roles = (
            self.policy.static_obstacle_classes | self.policy.dynamic_obstacle_classes
        )
        for role, event, footprint_frame in bound_events:
            if (
                event.source, event.frame_id, event.frame_seq,
                event.capture_monotonic_ns, event.image,
            ) != anchor_key:
                raise ValueError("all map events must bind the exact same capture frame")
            event.validate()
            if not event.model.sha256:
                raise ValueError("map event model SHA-256 is required")
            if role in lineage:
                raise ValueError("map model roles must be unique within a frame")
            lineage[role] = event.model.sha256
            footprints_by_track: dict[str, Any] = {}
            if footprint_frame is not None:
                footprint_frame.validate(event)
                if any(item.class_name not in obstacle_roles for item in footprint_frame.footprints):
                    raise ValueError("obstacle footprint class has no obstacle map role")
                for item in footprint_frame.footprints:
                    expected_dynamic = item.class_name in self.policy.dynamic_obstacle_classes
                    if item.dynamic != expected_dynamic:
                        raise ValueError(
                            "obstacle footprint dynamic role conflicts with map policy"
                        )
                footprints_by_track = {
                    item.track_id: item for item in footprint_frame.footprints
                }
            prepared.append((event, footprints_by_track))
        age_ms = (now_monotonic_ns - anchor.capture_monotonic_ns) / 1_000_000.0
        if age_ms > self.policy.maximum_event_age_ms:
            raise ValueError("vision event is too stale for map fusion")
        timestamp_s = anchor.capture_monotonic_ns / 1_000_000_000.0
        self.grid.prune_candidate_litter(timestamp_s)
        self.grid.prune_unconfirmed_litter(timestamp_s)
        if self._last_capture_ns >= 0:
            self.grid.decay_dynamic(
                (anchor.capture_monotonic_ns - self._last_capture_ns) / 1_000_000_000.0
            )

        counts = {"candidate_litter": 0, "static_obstacle": 0, "dynamic_obstacle": 0}
        ignored: dict[str, int] = {}
        dynamic_observations: list[DynamicObservation] = []

        def ignore(reason: str) -> None:
            ignored[reason] = ignored.get(reason, 0) + 1

        for event, footprints_by_track in prepared:
          for detection in event.detections:
            is_static = detection.class_name in self.policy.static_obstacle_classes
            is_dynamic = detection.class_name in self.policy.dynamic_obstacle_classes
            footprint = footprints_by_track.get(detection.track_id)
            if is_static or is_dynamic:
                if footprint is not None:
                    if footprint.confidence < self.policy.minimum_position_confidence:
                        ignore("footprint_confidence_low")
                        continue
                    in_map = [
                        point for point in footprint.points_map_xy_m
                        if self.grid.world_to_cell(*point) is not None
                    ]
                    if len(in_map) < 3:
                        ignore("footprint_outside_map")
                        continue
                    self.grid.update_obstacle_endpoints(
                        in_map,
                        dynamic=is_dynamic,
                        label=detection.class_name,
                        score=detection.score,
                        timestamp_s=timestamp_s,
                    )
                    counts["dynamic_obstacle" if is_dynamic else "static_obstacle"] += 1
                    if is_dynamic:
                        dynamic_observations.append(DynamicObservation(
                            detection.class_name,
                            sum(point[0] for point in in_map) / len(in_map),
                            sum(point[1] for point in in_map) / len(in_map),
                            detection.score,
                            detection.track_id,
                        ))
                    continue
                if self.policy.require_obstacle_footprints:
                    ignore("required_obstacle_footprint_missing")
                    continue
            position = detection.position
            if not position.valid:
                ignore("position_invalid")
                continue
            if position.frame != "map":
                ignore("position_not_map")
                continue
            if float(position.confidence) < self.policy.minimum_position_confidence:
                ignore("position_confidence_low")
                continue
            if abs(float(position.z_m)) > self.policy.maximum_abs_ground_z_m:
                ignore("position_not_ground_contact")
                continue
            x_m, y_m = float(position.x_m), float(position.y_m)
            if self.grid.world_to_cell(x_m, y_m) is None:
                ignore("position_outside_map")
                continue
            if detection.class_name in self.policy.candidate_litter_classes:
                if not event.model.sha256:
                    ignore("candidate_model_sha_missing")
                    continue
                self.grid.update_candidate_litter(
                    [(x_m, y_m)],
                    label=detection.class_name,
                    score=detection.score,
                    timestamp_s=timestamp_s,
                )
                self._candidates[(event.model.sha256, detection.track_id)] = _CandidateState(
                    target_id=detection.track_id,
                    class_name=detection.class_name,
                    score=detection.score,
                    x_m=x_m,
                    y_m=y_m,
                    z_m=float(position.z_m),
                    position_method=position.method,
                    capture_monotonic_ns=event.capture_monotonic_ns,
                    model_sha256=event.model.sha256,
                )
                counts["candidate_litter"] += 1
            elif is_static:
                self.grid.update_obstacle_endpoints(
                    [(x_m, y_m)], dynamic=False, label=detection.class_name,
                    score=detection.score, timestamp_s=timestamp_s,
                )
                counts["static_obstacle"] += 1
            elif is_dynamic:
                self.grid.update_obstacle_endpoints(
                    [(x_m, y_m)], dynamic=True, label=detection.class_name,
                    score=detection.score, timestamp_s=timestamp_s,
                )
                counts["dynamic_obstacle"] += 1
                dynamic_observations.append(DynamicObservation(
                    detection.class_name, x_m, y_m, detection.score,
                    detection.track_id,
                ))
            else:
                ignore("class_has_no_map_role")
        dynamic_report = None
        if self.dynamic_tracker is not None:
            update = self.dynamic_tracker.update(timestamp_s, dynamic_observations)
            self.grid.clear_dynamic_predictions()
            for prediction in update.predictions:
                self.grid.update_dynamic_prediction(
                    (
                        (point.x_m, point.y_m, point.radius_m, point.confidence)
                        for point in prediction.points
                    ),
                    track_id=prediction.track_id,
                    label=prediction.label,
                    velocity_xy_mps=prediction.velocity_xy_mps,
                )
            dynamic_report = update.to_dict()
        self._last_frame_seq = anchor.frame_seq
        self._last_capture_ns = anchor.capture_monotonic_ns
        return {
            "schema": "cleaner.vision-map-ingest/1.0",
            "frame_seq": anchor.frame_seq,
            "capture_monotonic_ns": anchor.capture_monotonic_ns,
            "model_lineage": lineage,
            "map_lineage_id": self.grid.lineage_id,
            "map_revision": self.grid.revision,
            "accepted": counts,
            "ignored": ignored,
            "dynamic_tracking": dynamic_report,
            "free_space_inferred": False,
            "motion_authorized": False,
        }

    def promote_candidate(
        self,
        evidence: PromotionEvidence,
        *,
        radius_m: float,
    ) -> GarbageTarget:
        evidence.validate()
        state = self._candidates.get((evidence.model_sha256, evidence.target_id))
        if state is None:
            if any(track_id == evidence.target_id for _sha, track_id in self._candidates):
                raise ValueError("promotion evidence does not bind the latest candidate observation")
            raise ValueError("promotion target is not a current mapped candidate")
        expected = (
            evidence.class_name == state.class_name
            and evidence.model_sha256 == state.model_sha256
            and evidence.observation_capture_monotonic_ns == state.capture_monotonic_ns
            and evidence.position_method == state.position_method
            and math.isclose(evidence.x_m, state.x_m, abs_tol=1e-6)
            and math.isclose(evidence.y_m, state.y_m, abs_tol=1e-6)
        )
        if not expected:
            raise ValueError("promotion evidence does not bind the latest candidate observation")
        if state.score < self.policy.minimum_litter_promotion_score:
            raise ValueError(
                "candidate score is below the validation-frozen promotion threshold"
            )
        if not self._promotion_area_is_obstacle_clear(
            state.x_m, state.y_m, radius_m
        ):
            raise ValueError("candidate cleaning area lacks internal obstacle clearance")
        if evidence.position_std_m > self.policy.maximum_promoted_position_std_m:
            raise ValueError("promotion localization uncertainty exceeds policy")
        promoted = self.grid.promote_candidate_litter(
            (state.x_m, state.y_m),
            radius_m,
            label=state.class_name,
            timestamp_s=evidence.verified_monotonic_ns / 1_000_000_000.0,
            traversable_surface=evidence.traversable_surface,
            within_cleaner_capacity=evidence.within_cleaner_capacity,
            hazard_clear=evidence.hazard_clear,
            verification_source=evidence.verification_source,
        )
        if promoted <= 0:
            raise ValueError("candidate lacks temporal confirmation or has expired")
        return GarbageTarget(
            target_id=state.target_id,
            class_name=state.class_name,
            score=state.score,
            pose=TargetPose("map", state.x_m, state.y_m, state.z_m),
            localization=LocalizationEvidence(
                state.position_method,
                evidence.position_std_m,
                state.capture_monotonic_ns,
            ),
            status="selected",
        )


def _build_energy_route_plan(
    grid: SemanticOccupancyGrid,
    start: Pose2D,
    *,
    planner_config: PlannerConfig | None = None,
    speed_governor_decision: SpeedGovernorDecision | None = None,
) -> tuple[RoutePlan, dict[str, Any] | None]:
    """Create one immutable route identity for every downstream preview view."""
    config = planner_config or PlannerConfig(
        minimum_litter_observations=grid.config.litter_confirmation_hits
    )
    if config.minimum_litter_observations < grid.config.litter_confirmation_hits:
        raise ValueError("planner observation gate is weaker than map confirmation gate")
    governor_payload = None
    if speed_governor_decision is not None:
        speed_governor_decision.validate()
        governor_payload = speed_governor_decision.to_dict()
        governor_sha256 = hashlib.sha256(
            json.dumps(
                governor_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        cap = speed_governor_decision.engineering_preview_speed_cap_mps
        if cap <= 0.0:
            raise ValueError("speed governor forbids a nonzero route preview")
        # The plan remains an engineering preview when target-vehicle gates are
        # incomplete, but even its withheld commands must not imply a speed
        # above the stopping-distance solution.
        config = replace(
            config,
            cruise_speed_mps=min(config.cruise_speed_mps, cap),
            cautious_speed_mps=min(config.cautious_speed_mps, cap),
            cleaning_speed_mps=min(config.cleaning_speed_mps, cap),
            speed_profile_provenance={
                **dict(config.speed_profile_provenance),
                "speed_governor_schema": "cleaner.vision-speed-governor-decision/1.0",
                "engineering_preview_speed_cap_mps": cap,
                "enforced_speed_cap_mps": speed_governor_decision.enforced_speed_cap_mps,
                "ready_for_external_motion_gate": (
                    speed_governor_decision.ready_for_external_motion_gate
                ),
                "speed_governor_decision_sha256": governor_sha256,
            },
        )
    plan = EnergyAwarePlanner(grid, config).plan(start)
    plan.verify_plan_id()
    return plan, governor_payload


def _energy_route_preview_from_plan(
    grid: SemanticOccupancyGrid,
    plan: RoutePlan,
    *,
    governor_payload: dict[str, Any] | None,
    speed_governor_decision: SpeedGovernorDecision | None,
) -> dict[str, Any]:
    plan.verify_plan_id()
    full = plan.to_dict()
    digest = hashlib.sha256(
        json.dumps(full, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    result = {
        "schema": "cleaner.energy-route-preview/1.1",
        "execute": False,
        "motion_authorized": False,
        "dispatch": None,
        "plan_id": plan.plan_id,
        "full_plan_sha256": digest,
        "map_lineage_id": grid.lineage_id,
        "map_revision": grid.revision,
        "summary": full["summary"],
        "route_search": full["route_search"],
        "legs": full["legs"],
        "safety_envelope": full["safety_envelope"],
        "speed_profile": full["speed_profile"],
        "controller_commands_withheld": len(full["commands"]),
        "controller_speed_cap_mps": (
            speed_governor_decision.enforced_speed_cap_mps
            if speed_governor_decision is not None else 0.0
        ),
    }
    if governor_payload is not None:
        result["speed_governor"] = governor_payload
    return result


def build_energy_route_preview(
    grid: SemanticOccupancyGrid,
    start: Pose2D,
    *,
    planner_config: PlannerConfig | None = None,
    speed_governor_decision: SpeedGovernorDecision | None = None,
) -> dict[str, Any]:
    plan, governor_payload = _build_energy_route_plan(
        grid,
        start,
        planner_config=planner_config,
        speed_governor_decision=speed_governor_decision,
    )
    return _energy_route_preview_from_plan(
        grid,
        plan,
        governor_payload=governor_payload,
        speed_governor_decision=speed_governor_decision,
    )


def build_route_planning_preview_bundle(
    grid: SemanticOccupancyGrid,
    start: Pose2D,
    *,
    planner_config: PlannerConfig | None = None,
    speed_governor_decision: SpeedGovernorDecision | None = None,
) -> dict[str, Any]:
    """Build route, controller and 0x0103 previews from the exact same plan.

    This is deliberately a preview-only composition boundary.  It never opens
    an IPC transport and never invokes ``cleaner-ai``.  A future executor can
    consume the returned route identity only after independently verifying the
    full plan hash, current map revision and every vehicle safety gate.
    """
    from .route_primitive_preview import (
        build_controller_primitive_preview,
        build_follow_route_preview_request,
    )

    plan, governor_payload = _build_energy_route_plan(
        grid,
        start,
        planner_config=planner_config,
        speed_governor_decision=speed_governor_decision,
    )
    route = _energy_route_preview_from_plan(
        grid,
        plan,
        governor_payload=governor_payload,
        speed_governor_decision=speed_governor_decision,
    )
    controller = build_controller_primitive_preview(plan)
    request = build_follow_route_preview_request(plan)
    identities = {
        route["plan_id"],
        controller["route_id"],
        request["plan"]["actions"][0]["parameters"]["route_id"],
    }
    if len(identities) != 1:
        raise RuntimeError("route preview components do not share one plan identity")
    hashes = {route["full_plan_sha256"], controller["full_plan_sha256"]}
    if len(hashes) != 1:
        raise RuntimeError("route and controller previews do not share one full-plan hash")
    return {
        "schema": "cleaner.route-planning-preview-bundle/1.0",
        "execute": False,
        "confirmed": False,
        "motion_authorized": False,
        "dispatch": None,
        "route_id": plan.plan_id,
        "full_plan_sha256": route["full_plan_sha256"],
        "map_lineage_id": grid.lineage_id,
        "map_revision": grid.revision,
        "energy_route_preview": route,
        "controller_primitive_preview": controller,
        "follow_route_preview_request": request,
        "execution_blockers": list(controller["execution_blockers"]),
    }
