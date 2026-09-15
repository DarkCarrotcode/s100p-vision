from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Pose2D
from .mapping import SemanticOccupancyGrid
from .safety import SpatialSafetyEnvelope


# Heading order is counter-clockwise in map coordinates. Grid row decreases
# as map y increases.
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (-1, 1), (-1, 0), (-1, -1),
    (0, -1), (1, -1), (1, 0), (1, 1),
)


@dataclass(frozen=True)
class PlannerConfig:
    obstacle_probability: float = 0.62
    vehicle_radius_m: float = 0.35
    safety_margin_m: float = 0.25
    perception_mapping_error_m: float = 0.0
    vehicle_localization_error_m: float = 0.0
    control_tracking_error_m: float = 0.0
    dynamic_motion_allowance_m: float = 0.0
    safety_provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)
    extra_clearance_m: float = 0.30
    litter_threshold: float = 0.40
    minimum_litter_observations: int = 1
    cleaning_radius_m: float = 0.35
    maximum_targets: int = 24
    candidate_targets: int = 8
    route_beam_width: int = 4
    route_search_mode: str = "auto"
    route_exact_max_targets: int = 4
    time_priority_wh_per_s: float = 0.02
    turn_cost_per_rad: float = 0.22
    unknown_cost_per_m: float = 0.20
    near_obstacle_cost_per_m: float = 0.65
    target_reward_weight: float = 0.40
    cruise_speed_mps: float = 1.20
    cautious_speed_mps: float = 0.45
    cleaning_speed_mps: float = 0.45
    cautious_gap_merge_m: float = 0.30
    cautious_deceleration_mps2: float = 0.80
    speed_command_latency_s: float = 0.15
    speed_profile_provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)
    angular_speed_deg_s: float = 70.0
    clean_lead_m: float = 0.80
    drive_energy_wh_per_m: float = 0.75
    turn_energy_wh_per_rad: float = 0.18
    cleaner_power_w: float = 180.0
    idle_power_w: float = 35.0

    def safety_envelope(self) -> SpatialSafetyEnvelope:
        return SpatialSafetyEnvelope(
            vehicle_radius_m=self.vehicle_radius_m,
            safety_margin_m=self.safety_margin_m,
            perception_mapping_error_m=self.perception_mapping_error_m,
            vehicle_localization_error_m=self.vehicle_localization_error_m,
            control_tracking_error_m=self.control_tracking_error_m,
            dynamic_motion_allowance_m=self.dynamic_motion_allowance_m,
            provenance=self.safety_provenance,
        )


@dataclass(frozen=True)
class CleaningTarget:
    target_id: int
    row: int
    col: int
    x_m: float
    y_m: float
    score: float
    cell_count: int


@dataclass
class PlanLeg:
    target: CleaningTarget
    cells: list[tuple[int, int]]
    waypoints_xy_m: list[tuple[float, float]]
    search_cost: float


@dataclass
class RoutePlan:
    start: Pose2D
    plan_identity_schema: str = "sanitation-plan-identity/2"
    plan_id: str = ""
    source_map_revision: int = 0
    source_map_lineage_id: str = ""
    cleaning_radius_m: float = 0.35
    safety_envelope: dict = field(default_factory=dict)
    speed_profile: dict = field(default_factory=dict)
    legs: list[PlanLeg] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    unreachable_target_ids: list[int] = field(default_factory=list)
    deferred_targets: list[CleaningTarget] = field(default_factory=list)
    path_length_m: float = 0.0
    total_turn_deg: float = 0.0
    estimated_time_s: float = 0.0
    estimated_energy_wh: float = 0.0
    optimization_score: float = 0.0
    route_search: dict = field(default_factory=dict)

    def identity_payload(self) -> dict:
        payload = {
            "schema": self.plan_identity_schema,
            "start": asdict(self.start),
            "source_map_revision": self.source_map_revision,
            "source_map_lineage_id": self.source_map_lineage_id,
            "cleaning_radius_m": self.cleaning_radius_m,
            "safety_envelope": self.safety_envelope,
            "speed_profile": self.speed_profile,
            "legs": [
                {
                    "target": asdict(leg.target),
                    "waypoints_xy_m": [list(point) for point in leg.waypoints_xy_m],
                }
                for leg in self.legs
            ],
            "commands": self.commands,
            "unreachable_target_ids": self.unreachable_target_ids,
        }
        # Preserve the identity of legacy /2 plans whose target set did not
        # exceed the realtime cap, while binding every explicitly deferred
        # target whenever truncation is actually needed.
        if self.deferred_targets:
            payload["deferred_targets"] = [asdict(target) for target in self.deferred_targets]
        if self.route_search.get("schema") == "sanitation-route-search/2":
            payload["route_search"] = self.route_search
        return payload

    @property
    def deferred_target_ids(self) -> list[int]:
        return [target.target_id for target in self.deferred_targets]

    def computed_plan_id(self) -> str:
        fingerprint = json.dumps(
            self.identity_payload(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(fingerprint).hexdigest()[:16]

    def verify_plan_id(self) -> None:
        if self.plan_identity_schema != "sanitation-plan-identity/2":
            raise ValueError("plan lacks the current full-content identity schema")
        expected = self.computed_plan_id()
        if self.plan_id != expected:
            raise ValueError(
                f"plan_id does not match plan content: {self.plan_id} != {expected}"
            )

    def to_dict(self) -> dict:
        return {
            "protocol_version": "sanitation-mcu/1",
            "plan_identity_schema": self.plan_identity_schema,
            "plan_id": self.plan_id,
            "source_map_revision": self.source_map_revision,
            "source_map_lineage_id": self.source_map_lineage_id,
            "cleaning_radius_m": self.cleaning_radius_m,
            "safety_envelope": self.safety_envelope,
            "speed_profile": self.speed_profile,
            "frame": "map",
            "start": asdict(self.start),
            "summary": {
                "visited_targets": len(self.legs),
                "unreachable_targets": len(self.unreachable_target_ids),
                "deferred_targets": len(self.deferred_target_ids),
                "mapped_targets": self.route_search.get("mapped_target_count"),
                "selected_targets": self.route_search.get("selected_target_count"),
                "path_length_m": self.path_length_m,
                "total_turn_deg": self.total_turn_deg,
                "estimated_time_s": self.estimated_time_s,
                "estimated_energy_wh": self.estimated_energy_wh,
                "optimization_score": self.optimization_score,
            },
            "route_search": self.route_search,
            "legs": [
                {
                    "target": asdict(leg.target),
                    "search_cost": leg.search_cost,
                    "waypoints_xy_m": [list(point) for point in leg.waypoints_xy_m],
                }
                for leg in self.legs
            ],
            "commands": self.commands,
            "unreachable_target_ids": self.unreachable_target_ids,
            "deferred_target_ids": self.deferred_target_ids,
            "deferred_targets": [asdict(target) for target in self.deferred_targets],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RoutePlan":
        if payload.get("protocol_version") != "sanitation-mcu/1":
            raise ValueError("unsupported or missing plan protocol_version")
        start = Pose2D(**payload["start"])
        summary = payload.get("summary", {})
        deferred_targets = [
            CleaningTarget(**record) for record in payload.get("deferred_targets", [])
        ]
        declared_deferred_ids = payload.get("deferred_target_ids")
        if declared_deferred_ids is not None and [
            int(value) for value in declared_deferred_ids
        ] != [target.target_id for target in deferred_targets]:
            raise ValueError("deferred_target_ids do not match deferred_targets")
        if "deferred_targets" in summary and int(summary["deferred_targets"]) != len(deferred_targets):
            raise ValueError("deferred target summary does not match deferred_targets")
        route_search = dict(payload.get("route_search", {}))
        if route_search.get("schema") == "sanitation-route-search/2":
            try:
                mapped_count = int(route_search["mapped_target_count"])
                selected_count = int(route_search["selected_target_count"])
                deferred_count = int(route_search["deferred_target_count"])
                precheck_unreachable_count = int(
                    route_search.get("precheck_unreachable_target_count", 0)
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("route search target accounting is invalid") from exc
            unreachable_ids = [
                int(value) for value in payload.get("unreachable_target_ids", [])
            ]
            if (
                min(
                    mapped_count,
                    selected_count,
                    deferred_count,
                    precheck_unreachable_count,
                ) < 0
                or mapped_count
                != selected_count + deferred_count + precheck_unreachable_count
                or deferred_count != len(deferred_targets)
                or int(route_search.get("target_count", -1)) != selected_count
                or precheck_unreachable_count > len(set(unreachable_ids))
            ):
                raise ValueError("route search target accounting is inconsistent")
            if summary.get("mapped_targets") != mapped_count or summary.get("selected_targets") != selected_count:
                raise ValueError("route target summary does not match route search accounting")
        plan = cls(
            start=start,
            plan_identity_schema=str(payload.get("plan_identity_schema", "legacy")),
            plan_id=str(payload.get("plan_id", "")),
            source_map_revision=int(payload.get("source_map_revision", 0)),
            source_map_lineage_id=str(payload.get("source_map_lineage_id", "")),
            cleaning_radius_m=float(payload.get("cleaning_radius_m", 0.35)),
            safety_envelope=dict(payload.get("safety_envelope", {})),
            speed_profile=dict(payload.get("speed_profile", {})),
            commands=list(payload.get("commands", [])),
            unreachable_target_ids=[int(value) for value in payload.get("unreachable_target_ids", [])],
            deferred_targets=deferred_targets,
            path_length_m=float(summary.get("path_length_m", 0.0)),
            total_turn_deg=float(summary.get("total_turn_deg", 0.0)),
            estimated_time_s=float(summary.get("estimated_time_s", 0.0)),
            estimated_energy_wh=float(summary.get("estimated_energy_wh", 0.0)),
            optimization_score=float(summary.get("optimization_score", 0.0)),
            route_search=route_search,
        )
        for raw_leg in payload.get("legs", []):
            target = CleaningTarget(**raw_leg["target"])
            waypoints = [tuple(float(value) for value in point) for point in raw_leg.get("waypoints_xy_m", [])]
            plan.legs.append(PlanLeg(
                target=target,
                cells=[],
                waypoints_xy_m=waypoints,
                search_cost=float(raw_leg.get("search_cost", 0.0)),
            ))
        if plan.plan_identity_schema == "sanitation-plan-identity/2":
            plan.verify_plan_id()
        return plan


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    rows, cols = mask.shape
    padded = np.pad(mask, radius, constant_values=False)
    output = np.zeros_like(mask)
    for dr in range(-radius, radius + 1):
        max_dc = int(math.floor(math.sqrt(max(0, radius * radius - dr * dr))))
        for dc in range(-max_dc, max_dc + 1):
            output |= padded[radius + dr : radius + dr + rows, radius + dc : radius + dc + cols]
    return output


def _angle_delta_deg(target: float, source: float) -> float:
    return (target - source + 180.0) % 360.0 - 180.0


class EnergyAwarePlanner:
    """Orientation-aware A* plus multi-litter routing and MCU primitives."""

    def __init__(self, grid: SemanticOccupancyGrid, config: PlannerConfig | None = None):
        self.grid = grid
        self.config = config or PlannerConfig()
        self._target_service_cells: dict[int, frozenset[tuple[int, int]]] = {}
        self._validate_motion_config()
        self.safety_envelope = self.config.safety_envelope()
        static = grid.probabilities(False)
        dynamic = grid.probabilities(True)
        raw_static = static >= self.config.obstacle_probability
        raw_dynamic = dynamic >= self.config.obstacle_probability
        # A grid path is expressed through cell centres while an occupied cell
        # represents an area, not a dimensionless point.  Include the occupied
        # cell half-diagonal so a route that is free in the dilated raster also
        # satisfies the requested clearance in continuous map coordinates.
        cell_guard_m = grid.config.resolution_m * math.sqrt(2.0) / 2.0
        static_guard_m = cell_guard_m if self.safety_envelope.static_required_clearance_m > 0.0 else 0.0
        dynamic_guard_m = cell_guard_m if self.safety_envelope.dynamic_required_clearance_m > 0.0 else 0.0
        static_cells = int(math.ceil(
            (self.safety_envelope.static_required_clearance_m + static_guard_m)
            / grid.config.resolution_m
        ))
        dynamic_cells = int(math.ceil(
            (self.safety_envelope.dynamic_required_clearance_m + dynamic_guard_m)
            / grid.config.resolution_m
        ))
        self.blocked = _dilate(raw_static, static_cells) | _dilate(raw_dynamic, dynamic_cells)
        extra_cells = int(math.ceil(self.config.extra_clearance_m / grid.config.resolution_m))
        self.near_obstacle = _dilate(self.blocked, extra_cells) & ~self.blocked
        self.occupancy = np.maximum(static, dynamic)

    def _validate_motion_config(self) -> None:
        if (
            not math.isfinite(self.config.obstacle_probability)
            or not 0.0 < self.config.obstacle_probability < 1.0
        ):
            raise ValueError("obstacle_probability must be finite and in (0, 1)")
        if self.grid.config.occupied_probability <= self.config.obstacle_probability:
            raise ValueError(
                "grid occupied_probability must exceed planner obstacle_probability "
                "so one accepted obstacle observation blocks"
            )
        if self.config.route_search_mode not in {"beam", "auto", "exact"}:
            raise ValueError("route_search_mode must be one of beam, auto or exact")
        if self.config.route_exact_max_targets < 1:
            raise ValueError("route_exact_max_targets must be at least one")
        if self.config.maximum_targets < 1:
            raise ValueError("maximum_targets must be at least one")
        if self.config.candidate_targets < 1:
            raise ValueError("candidate_targets must be at least one")
        if self.config.route_beam_width < 1:
            raise ValueError("route_beam_width must be at least one")
        if not math.isfinite(self.config.litter_threshold) or self.config.litter_threshold <= 0.0:
            raise ValueError("litter_threshold must be positive and finite")
        if self.config.minimum_litter_observations < 1:
            raise ValueError("minimum_litter_observations must be at least one")
        if not math.isfinite(self.config.cruise_speed_mps) or self.config.cruise_speed_mps <= 0.0:
            raise ValueError("cruise_speed_mps must be positive and finite")
        if not math.isfinite(self.config.cautious_speed_mps) or self.config.cautious_speed_mps <= 0.0:
            raise ValueError("cautious_speed_mps must be positive and finite")
        if self.config.cautious_speed_mps > self.config.cruise_speed_mps:
            raise ValueError("cautious_speed_mps must not exceed cruise_speed_mps")
        if not math.isfinite(self.config.cleaning_speed_mps) or self.config.cleaning_speed_mps <= 0.0:
            raise ValueError("cleaning_speed_mps must be positive and finite")
        if self.config.cleaning_speed_mps > self.config.cruise_speed_mps:
            raise ValueError("cleaning_speed_mps must not exceed cruise_speed_mps")
        if (
            not math.isfinite(self.config.cautious_deceleration_mps2)
            or self.config.cautious_deceleration_mps2 <= 0.0
        ):
            raise ValueError("cautious_deceleration_mps2 must be positive and finite")
        if not math.isfinite(self.config.speed_command_latency_s) or self.config.speed_command_latency_s < 0.0:
            raise ValueError("speed_command_latency_s must be nonnegative and finite")
        if not math.isfinite(self.config.clean_lead_m) or self.config.clean_lead_m < 0.0:
            raise ValueError("clean_lead_m must be nonnegative and finite")

    def cautious_braking_preview_m(self) -> float:
        """Distance needed to reach cautious speed before the geometric near zone."""
        cruise = self.config.cruise_speed_mps
        cautious = self.config.cautious_speed_mps
        braking = max(0.0, cruise * cruise - cautious * cautious) / (
            2.0 * self.config.cautious_deceleration_mps2
        )
        return cruise * self.config.speed_command_latency_s + braking

    def _speed_profile_dict(self) -> dict:
        provenance = dict(self.config.speed_profile_provenance)
        qualified = (
            provenance.get("schema") == "sanitation-motion-profile-calibration/2"
            and provenance.get("evidence_scope") == "target_vehicle"
            and provenance.get("qualified") is True
        )
        return {
            "schema": "sanitation-speed-profile/1",
            "cruise_speed_mps": self.config.cruise_speed_mps,
            "cautious_speed_mps": self.config.cautious_speed_mps,
            "cleaning_speed_mps": self.config.cleaning_speed_mps,
            "clean_lead_m": self.config.clean_lead_m,
            "cautious_deceleration_mps2": self.config.cautious_deceleration_mps2,
            "speed_command_latency_s": self.config.speed_command_latency_s,
            "required_braking_preview_m": self.cautious_braking_preview_m(),
            "provenance": provenance,
            "qualified_for_target_vehicle": qualified,
            "semantics": "cautious command begins early enough to absorb controller latency and deceleration before the geometric near-obstacle zone",
        }

    def extract_targets(self) -> list[CleaningTarget]:
        if self.config.minimum_litter_observations < 1:
            raise ValueError("minimum_litter_observations must be at least one")
        mask = (
            (self.grid.litter_score >= self.config.litter_threshold)
            & (self.grid.litter_hits >= self.config.minimum_litter_observations)
        )
        visited = np.zeros_like(mask, dtype=bool)
        targets: list[CleaningTarget] = []
        self._target_service_cells = {}
        target_id = 0
        for row, col in np.argwhere(mask):
            row, col = int(row), int(col)
            if visited[row, col]:
                continue
            stack = [(row, col)]
            visited[row, col] = True
            component = []
            while stack:
                cr, cc = stack.pop()
                component.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < self.grid.rows and 0 <= nc < self.grid.cols and mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
            # Cover a large connected footprint with multiple cleaning-radius
            # service points. A leaf pile must not collapse to one centroid.
            radius_cells = (
                self.config.cleaning_radius_m / self.grid.config.resolution_m
            )
            uncovered = set(component)
            while uncovered:
                active = list(uncovered)
                weights = np.asarray([self.grid.litter_score[p] for p in active], dtype=float)
                weight_sum = float(weights.sum())
                centroid_r = sum(p[0] * w for p, w in zip(active, weights)) / weight_sum
                centroid_c = sum(p[1] * w for p, w in zip(active, weights)) / weight_sum
                center = min(active, key=lambda p: (p[0] - centroid_r) ** 2 + (p[1] - centroid_c) ** 2)
                # A litter centroid can itself be occupied by a low obstacle.
                # Move the vehicle service point only within the cleaner's
                # physical reach, then recompute which cells that *actual*
                # free service point covers.  The old implementation removed
                # cells around the blocked centroid before moving the target,
                # so a reported "serviced" pile could remain mostly uncleaned.
                free = self._nearest_free(
                    center,
                    max_radius=max(1, int(math.floor(radius_cells))),
                )
                if free is None:
                    # Preserve an explicit unreachable target rather than
                    # silently dropping litter that cannot be reached safely.
                    free = center
                service_cells = {
                    p for p in uncovered
                    if math.hypot(p[0] - free[0], p[1] - free[1]) <= radius_cells
                }
                if not service_cells:
                    service_cells = {center}
                    free = center
                uncovered.difference_update(service_cells)
                x_m, y_m = self.grid.cell_to_world(*free)
                service_score = float(sum(self.grid.litter_score[p] for p in service_cells))
                targets.append(CleaningTarget(
                    target_id, free[0], free[1], x_m, y_m,
                    service_score, len(service_cells),
                ))
                self._target_service_cells[target_id] = frozenset(service_cells)
                target_id += 1
        return sorted(targets, key=lambda item: (-item.score, item.target_id))

    def _nearest_free(self, cell: tuple[int, int], max_radius: int) -> tuple[int, int] | None:
        row, col = cell
        if 0 <= row < self.grid.rows and 0 <= col < self.grid.cols and not self.blocked[row, col]:
            return cell
        for radius in range(1, max_radius + 1):
            candidates = []
            for dr in range(-radius, radius + 1):
                for dc in (-radius, radius):
                    candidates.append((row + dr, col + dc))
            for dc in range(-radius + 1, radius):
                for dr in (-radius, radius):
                    candidates.append((row + dr, col + dc))
            for candidate in candidates:
                r, c = candidate
                if 0 <= r < self.grid.rows and 0 <= c < self.grid.cols and not self.blocked[r, c]:
                    return candidate
        return None

    def _reachable_mask(self, start_cell: tuple[int, int]) -> np.ndarray:
        """Return the exact 8-connected free component used by A*.

        The topology pass runs before the realtime target cap is applied. This
        prevents high-score litter behind a closed barrier from consuming the
        whole batch while lower-score reachable litter is incorrectly deferred.
        Diagonal transitions use the same no-corner-cutting rule as ``_astar``.
        """
        reachable = np.zeros_like(self.blocked, dtype=bool)
        if self.blocked[start_cell]:
            return reachable
        reachable[start_cell] = True
        stack = [start_cell]
        while stack:
            row, col = stack.pop()
            for dr, dc in DIRECTIONS:
                nr, nc = row + dr, col + dc
                if (
                    not (0 <= nr < self.grid.rows and 0 <= nc < self.grid.cols)
                    or reachable[nr, nc]
                    or self.blocked[nr, nc]
                ):
                    continue
                if dr and dc and (self.blocked[row, nc] or self.blocked[nr, col]):
                    continue
                reachable[nr, nc] = True
                stack.append((nr, nc))
        return reachable

    @staticmethod
    def _heading_index(yaw_deg: float) -> int:
        return int(round((yaw_deg % 360.0) / 45.0)) % 8

    def _step_cost(self, row: int, col: int, direction: int, previous_direction: int) -> float:
        dr, dc = DIRECTIONS[direction]
        distance = self.grid.config.resolution_m * (math.sqrt(2.0) if dr and dc else 1.0)
        turn_steps = min((direction - previous_direction) % 8, (previous_direction - direction) % 8)
        turn_cost = self.config.turn_cost_per_rad * math.radians(45.0 * turn_steps)
        probability = float(self.occupancy[row, col])
        unknown_fraction = min(1.0, max(0.0, (probability - 0.35) / 0.15))
        unknown_cost = distance * self.config.unknown_cost_per_m * unknown_fraction
        clearance_cost = distance * self.config.near_obstacle_cost_per_m if self.near_obstacle[row, col] else 0.0
        return distance + turn_cost + unknown_cost + clearance_cost

    def _astar(
        self,
        start_cell: tuple[int, int],
        start_heading: int,
        goal_cell: tuple[int, int],
    ) -> tuple[list[tuple[int, int]], float] | None:
        if self.blocked[start_cell] or self.blocked[goal_cell]:
            return None
        start = (start_cell[0], start_cell[1], start_heading)
        queue: list[tuple[float, float, tuple[int, int, int]]] = [(0.0, 0.0, start)]
        parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        cost_so_far = {start: 0.0}
        goal_state = None
        while queue:
            _, cost, state = heapq.heappop(queue)
            if cost != cost_so_far.get(state):
                continue
            row, col, heading = state
            if (row, col) == goal_cell:
                goal_state = state
                break
            for direction, (dr, dc) in enumerate(DIRECTIONS):
                nr, nc = row + dr, col + dc
                if not (0 <= nr < self.grid.rows and 0 <= nc < self.grid.cols) or self.blocked[nr, nc]:
                    continue
                if dr and dc and (self.blocked[row, nc] or self.blocked[nr, col]):
                    continue
                new_cost = cost + self._step_cost(nr, nc, direction, heading)
                next_state = (nr, nc, direction)
                if new_cost >= cost_so_far.get(next_state, math.inf):
                    continue
                cost_so_far[next_state] = new_cost
                parent[next_state] = state
                heuristic = math.hypot(goal_cell[0] - nr, goal_cell[1] - nc) * self.grid.config.resolution_m
                heapq.heappush(queue, (new_cost + heuristic, new_cost, next_state))
        if goal_state is None:
            return None
        states = [goal_state]
        while states[-1] != start:
            states.append(parent[states[-1]])
        states.reverse()
        cells = [(row, col) for row, col, _ in states]
        return self._smooth(cells), cost_so_far[goal_state]

    def _line_free(self, start: tuple[int, int], end: tuple[int, int]) -> bool:
        previous: tuple[int, int] | None = None
        for row, col in self.grid._bresenham(start, end):
            if self.blocked[row, col]:
                return False
            if previous is not None:
                previous_row, previous_col = previous
                row_step = row - previous_row
                col_step = col - previous_col
                if abs(row_step) > 1 or abs(col_step) > 1:
                    raise RuntimeError("bresenham emitted a non-adjacent raster step")
                if row_step and col_step and (
                    self.blocked[previous_row, col]
                    or self.blocked[row, previous_col]
                ):
                    return False
            previous = (row, col)
        return True

    def _segment_requires_caution(self, start: tuple[int, int], end: tuple[int, int]) -> bool:
        """Apply cautious speed when any part of a smoothed segment is near an obstacle."""
        return any(self.near_obstacle[row, col] for row, col in self.grid._bresenham(start, end))

    def _segment_drive_chunks(
        self,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        *,
        cleaning_start_m: float | None,
    ) -> list[tuple[float, bool, bool, str, float | None]]:
        """Split a straight segment at speed-zone and cleaner-state boundaries.

        Returns ``(distance_m, cleaning, cautious, speed_zone,
        near_obstacle_start_m)`` chunks. Sampling at half
        a grid cell prevents one near-obstacle cell from slowing an entire
        long smoothed segment while retaining conservative local speed. Short
        cruise islands next to a cautious zone are absorbed conservatively to
        avoid impractical speed chatter at cell boundaries.
        """
        dx, dy = end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]
        distance = math.hypot(dx, dy)
        if distance <= 1e-9:
            return []
        if cleaning_start_m is not None and (
            not math.isfinite(cleaning_start_m)
            or cleaning_start_m < -1e-9
            or cleaning_start_m > distance + 1e-9
        ):
            raise ValueError("cleaning_start_m must lie within the segment")
        sample_m = self.grid.config.resolution_m / 2.0
        cuts = {0.0, distance}
        steps = int(math.ceil(distance / sample_m))
        cuts.update(min(distance, index * sample_m) for index in range(1, steps))
        clean_start = None if cleaning_start_m is None else min(
            distance, max(0.0, float(cleaning_start_m))
        )
        if clean_start is not None:
            cuts.add(clean_start)
        ordered = sorted(cuts)
        atoms: list[list[float | bool | str]] = []
        for left, right in zip(ordered, ordered[1:]):
            if right - left <= 1e-12:
                continue
            midpoint = (left + right) / 2.0
            fraction = midpoint / distance
            cell = self.grid.world_to_cell(
                start_xy[0] + dx * fraction,
                start_xy[1] + dy * fraction,
            )
            geometric_caution = cell is None or bool(self.near_obstacle[cell])
            cleaning = bool(clean_start is not None and midpoint >= clean_start - 1e-12)
            chunk_distance = right - left
            atoms.append([
                chunk_distance,
                cleaning,
                geometric_caution,
                "near_obstacle" if geometric_caution else "cruise",
                geometric_caution,
            ])

        # A speed setpoint is not reached instantaneously.  Start the cautious
        # command far enough before every geometric near-obstacle interval to
        # cover command latency plus v^2 deceleration distance.  Only propagate
        # backward from original near-obstacle atoms, never from atoms marked by
        # this loop, otherwise the preview would spread to the entire segment.
        preview_m = self.cautious_braking_preview_m()
        distance_to_near = math.inf
        for atom in reversed(atoms):
            length = float(atom[0])
            if bool(atom[2]):
                distance_to_near = 0.0
            elif distance_to_near < preview_m - 1e-12:
                atom[2] = True
                atom[3] = "braking_preview"
                distance_to_near += length
            elif math.isfinite(distance_to_near):
                distance_to_near += length

        chunks: list[list[float | bool | str]] = []
        for length, cleaning, cautious, speed_zone, _ in atoms:
            if (
                chunks
                and bool(chunks[-1][1]) == bool(cleaning)
                and bool(chunks[-1][2]) == bool(cautious)
                and str(chunks[-1][3]) == str(speed_zone)
            ):
                chunks[-1][0] = float(chunks[-1][0]) + float(length)
            else:
                chunks.append([float(length), bool(cleaning), bool(cautious), str(speed_zone)])
        merge_limit = max(0.0, float(self.config.cautious_gap_merge_m))
        for index, chunk in enumerate(chunks):
            length, cleaning, cautious, _ = chunk
            if bool(cautious) or float(length) > merge_limit:
                continue
            left_cautious = (
                index > 0
                and bool(chunks[index - 1][1]) == bool(cleaning)
                and bool(chunks[index - 1][2])
            )
            right_cautious = (
                index + 1 < len(chunks)
                and bool(chunks[index + 1][1]) == bool(cleaning)
                and bool(chunks[index + 1][2])
            )
            if left_cautious or right_cautious:
                chunk[2] = True
                chunk[3] = "gap_merge"

        # Merge identical actuator states even when the semantic reason changes.
        # ``near_obstacle_start_m`` keeps the first geometric-zone offset so the
        # independent verifier can audit preview distance without forcing the
        # MCU to ACK several consecutive commands at the same speed.
        merged: list[list[float | bool | str | None]] = []
        atom_cursor = 0
        for length, cleaning, cautious, _ in chunks:
            remaining = float(length)
            subatoms: list[list[float | bool | str]] = []
            while remaining > 1e-9:
                atom = atoms[atom_cursor]
                atom_length = float(atom[0])
                subatoms.append(atom)
                remaining -= atom_length
                atom_cursor += 1
            geometric_offset = None
            traversed = 0.0
            for atom in subatoms:
                if bool(atom[4]) and geometric_offset is None:
                    geometric_offset = traversed
                traversed += float(atom[0])
            has_braking_preview = any(str(atom[3]) == "braking_preview" for atom in subatoms)
            if (
                merged
                and bool(merged[-1][1]) == bool(cleaning)
                and bool(merged[-1][2]) == bool(cautious)
            ):
                previous_length = float(merged[-1][0])
                if merged[-1][3] is None and geometric_offset is not None:
                    merged[-1][3] = previous_length + geometric_offset
                merged[-1][4] = bool(merged[-1][4]) or has_braking_preview
                merged[-1][0] = float(merged[-1][0]) + float(length)
            else:
                merged.append([
                    float(length), bool(cleaning), bool(cautious),
                    geometric_offset, has_braking_preview,
                ])
        result = []
        for length, cleaning, cautious, near_start, has_braking_preview in merged:
            if not bool(cautious):
                speed_zone = "cruise"
            elif near_start is None:
                speed_zone = "braking_preview" if bool(has_braking_preview) else "gap_merge"
            elif float(near_start) <= 1e-12:
                speed_zone = "near_obstacle"
            else:
                speed_zone = "braking_preview"
            result.append((
                float(length), bool(cleaning), bool(cautious), speed_zone,
                None if near_start is None else float(near_start),
            ))
        return result

    def _smooth(self, cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(cells) <= 2:
            return cells
        result = [cells[0]]
        index = 0
        while index < len(cells) - 1:
            next_index = len(cells) - 1
            while next_index > index + 1 and not self._line_free(cells[index], cells[next_index]):
                next_index -= 1
            result.append(cells[next_index])
            index = next_index
        return result

    def _single_leg_objective(
        self,
        start: Pose2D,
        leg: PlanLeg,
        discounted_reward_increment: float,
    ) -> float:
        """Return the additive final-objective contribution of one service leg.

        Every service leg ends with the cleaner disabled, so future command
        cost depends only on the arrival pose and remaining targets.  Building
        only the new leg avoids reconstructing every earlier command sequence
        at every dynamic-programming branch while preserving the exact final
        Wh/time/reward calculation.
        """
        draft = RoutePlan(
            start=start,
            source_map_revision=self.grid.revision,
            source_map_lineage_id=self.grid.lineage_id,
            cleaning_radius_m=self.config.cleaning_radius_m,
            safety_envelope=self.safety_envelope.to_dict(),
            speed_profile=self._speed_profile_dict(),
            legs=[leg],
        )
        self._build_commands(draft)
        return (
            draft.estimated_energy_wh
            + self.config.time_priority_wh_per_s * draft.estimated_time_s
            - self.config.target_reward_weight * discounted_reward_increment
        )

    def plan(self, start: Pose2D) -> RoutePlan:
        start_cell = self.grid.world_to_cell(start.x_m, start.y_m)
        if start_cell is None:
            raise ValueError("start pose lies outside the grid")
        start_cell = self._nearest_free(start_cell, max_radius=10)
        if start_cell is None:
            raise ValueError("no collision-free start cell")
        all_targets = self.extract_targets()
        reachability_precheck_applied = (
            len(all_targets) > self.config.maximum_targets
        )
        if reachability_precheck_applied:
            reachable = self._reachable_mask(start_cell)
            reachable_targets = [
                target
                for target in all_targets
                if reachable[target.row, target.col]
            ]
            precheck_unreachable_target_ids = [
                target.target_id
                for target in all_targets
                if not reachable[target.row, target.col]
            ]
        else:
            # With no cap pressure the normal orientation-aware A* search can
            # classify every extracted target without an extra full-grid pass.
            reachable_targets = all_targets
            precheck_unreachable_target_ids = []
        targets = reachable_targets[: self.config.maximum_targets]
        deferred_targets = list(
            reachable_targets[self.config.maximum_targets :]
        )
        requested_search_mode = self.config.route_search_mode
        if requested_search_mode == "exact" and len(targets) > self.config.route_exact_max_targets:
            raise ValueError(
                "exact route search target count exceeds route_exact_max_targets; "
                "use auto for deterministic beam fallback"
            )
        exact_search = requested_search_mode == "exact" or (
            requested_search_mode == "auto"
            and len(targets) <= self.config.route_exact_max_targets
        )
        used_search_mode = "exact" if exact_search else "beam"
        if not targets:
            plan = RoutePlan(
                start=start,
                source_map_revision=self.grid.revision,
                source_map_lineage_id=self.grid.lineage_id,
                cleaning_radius_m=self.config.cleaning_radius_m,
                safety_envelope=self.safety_envelope.to_dict(),
                speed_profile=self._speed_profile_dict(),
                route_search={
                    "schema": "sanitation-route-search/2",
                    "requested_mode": requested_search_mode,
                    "used_mode": "none",
                    "target_count": 0,
                    "mapped_target_count": len(all_targets),
                    "selected_target_count": 0,
                    "deferred_target_count": 0,
                    "precheck_unreachable_target_count": len(
                        precheck_unreachable_target_ids
                    ),
                    "reachability_precheck_applied": reachability_precheck_applied,
                    "litter_threshold": self.config.litter_threshold,
                    "minimum_litter_observations": self.config.minimum_litter_observations,
                    "exact_max_targets": self.config.route_exact_max_targets,
                    "optimality": "trivial_empty_target_set",
                    "beam_ranking": None,
                    "expanded_states": 0,
                    "generated_branches": 0,
                    "maximum_frontier": 0,
                    "terminal_states": 1,
                    "astar_cache_entries": 0,
                },
                unreachable_target_ids=list(precheck_unreachable_target_ids),
            )
            self._build_commands(plan)
            plan.optimization_score = plan.estimated_energy_wh + self.config.time_priority_wh_per_s * plan.estimated_time_s
            return plan

        target_by_id = {target.target_id: target for target in targets}
        radius_cells = (
            self.config.cleaning_radius_m / self.grid.config.resolution_m
        )
        astar_cache: dict[tuple, tuple[list[tuple[int, int]], float] | None] = {}
        initial = {
            "cell": start_cell,
            "heading": self._heading_index(start.yaw_deg),
            "yaw_deg": float(start.yaw_deg),
            "remaining": tuple(target.target_id for target in targets),
            "legs": [],
            "search_cost": 0.0,
            "serviced_score": 0.0,
            "discounted_reward": 0.0,
            "partial_optimization_score": 0.0,
        }
        active = [initial]
        terminal: list[dict] = []
        expanded_states = 0
        generated_branches = 0
        maximum_frontier = 1
        while active:
            expanded: list[dict] = []
            for state in active:
                expanded_states += 1
                remaining = [target_by_id[target_id] for target_id in state["remaining"]]
                if not remaining:
                    terminal.append(state)
                    continue
                ordered = sorted(
                    remaining,
                    key=lambda target: math.hypot(target.row - state["cell"][0], target.col - state["cell"][1]),
                )

                def expand(candidates: list[CleaningTarget]) -> list[dict]:
                    branches = []
                    for target in candidates:
                        key = (state["cell"], state["heading"], target.row, target.col)
                        if key not in astar_cache:
                            astar_cache[key] = self._astar(state["cell"], state["heading"], (target.row, target.col))
                        result = astar_cache[key]
                        if result is None:
                            continue
                        cells, cost = result
                        # With only turn/drive/cleaner primitives, a zero-length
                        # leg cannot prove that the sweeper traversed the target.
                        # Keep it pending instead of emitting a false reached
                        # checkpoint that no cleaning-drive ACK can authorize.
                        if len(cells) < 2:
                            continue
                        service_row, service_col = cells[-1]

                        def fully_covered(item: CleaningTarget) -> bool:
                            footprint = self._target_service_cells.get(item.target_id)
                            if footprint is None:
                                # Synthetic/injected targets represent point
                                # goals unless the caller provides footprints.
                                footprint = frozenset({(item.row, item.col)})
                            return all(
                                math.hypot(row - service_row, col - service_col)
                                <= radius_cells + 1e-12
                                for row, col in footprint
                            )

                        serviced = {
                            item.target_id for item in remaining
                            if fully_covered(item)
                        }
                        newly_serviced_score = sum(target_by_id[target_id].score for target_id in serviced)
                        service_target = CleaningTarget(
                            target.target_id, target.row, target.col, target.x_m, target.y_m,
                            newly_serviced_score,
                            sum(target_by_id[target_id].cell_count for target_id in serviced),
                        )
                        cumulative_search_cost = state["search_cost"] + cost
                        waypoints = [
                            self.grid.cell_to_world(row, col) for row, col in cells
                        ]
                        if not state["legs"] and waypoints:
                            # The A* state is quantized to a cell centre, but the
                            # vehicle starts at its measured continuous pose.
                            # Commands must include that offset instead of
                            # silently dropping up to half a cell per axis.
                            waypoints[0] = (float(start.x_m), float(start.y_m))
                        arrival_yaw_deg = math.degrees(math.atan2(
                            waypoints[-1][1] - waypoints[-2][1],
                            waypoints[-1][0] - waypoints[-2][0],
                        ))
                        heading = self._heading_index(arrival_yaw_deg)
                        leg = PlanLeg(service_target, cells, waypoints, cost)
                        discounted_reward_increment = (
                            math.log1p(newly_serviced_score) / (len(state["legs"]) + 1)
                        )
                        leg_start = Pose2D(
                            float(waypoints[0][0]),
                            float(waypoints[0][1]),
                            float(state["yaw_deg"]),
                        )
                        branches.append({
                            "cell": cells[-1], "heading": heading,
                            "yaw_deg": arrival_yaw_deg,
                            "remaining": tuple(item.target_id for item in remaining if item.target_id not in serviced),
                            "legs": [*state["legs"], leg],
                            "search_cost": cumulative_search_cost,
                            "serviced_score": state["serviced_score"] + newly_serviced_score,
                            # Earlier service receives a larger bounded reward.
                            # log1p prevents a large multi-frame pile from
                            # overwhelming energy and time indefinitely.
                            "discounted_reward": state["discounted_reward"]
                            + discounted_reward_increment,
                            "partial_optimization_score": state["partial_optimization_score"]
                            + self._single_leg_objective(
                                leg_start,
                                leg,
                                discounted_reward_increment,
                            ),
                        })
                    return branches

                shortlist = ordered if exact_search else ordered[: self.config.candidate_targets]
                branches = expand(shortlist)
                # A wall can isolate every nearby target while a farther target
                # remains reachable.  Do not declare the entire map unreachable
                # merely because the real-time shortlist failed.
                if not branches and len(shortlist) < len(ordered):
                    branches = expand(ordered[len(shortlist) :])
                if branches:
                    generated_branches += len(branches)
                    expanded.extend(branches)
                else:
                    terminal.append(state)
            if not expanded:
                break
            deduplicated: dict[tuple, dict] = {}
            for state in expanded:
                key = (
                    state["cell"],
                    state["heading"],
                    round(state["yaw_deg"], 12) if exact_search else None,
                    state["remaining"],
                    len(state["legs"]) if exact_search else None,
                )
                # Use the same executable-command energy/time/reward objective
                # for state dominance in both exact and bounded search. The
                # legacy beam used raw A* geometry cost here, which could prune
                # a route that was cheaper after turn time, cleaner power and
                # calibrated drive energy were accounted for.
                ranking_value = state["partial_optimization_score"]
                previous_value = (
                    deduplicated[key]["partial_optimization_score"]
                    if key in deduplicated else None
                )
                if previous_value is None or ranking_value < previous_value:
                    deduplicated[key] = state
            if exact_search:
                active = sorted(
                    deduplicated.values(),
                    key=lambda state: (
                        state["partial_optimization_score"],
                        state["remaining"],
                        state["cell"],
                        state["heading"],
                    ),
                )
            else:
                active = sorted(
                    deduplicated.values(),
                    key=lambda state: (
                        state["partial_optimization_score"],
                        len(state["remaining"]),
                        state["remaining"],
                        state["cell"],
                        state["heading"],
                    ),
                )[: self.config.route_beam_width]
            maximum_frontier = max(maximum_frontier, len(active))

        candidates: list[tuple[tuple, RoutePlan]] = []
        route_search = {
            "schema": "sanitation-route-search/2",
            "requested_mode": requested_search_mode,
            "used_mode": used_search_mode,
            "target_count": len(targets),
            "mapped_target_count": len(all_targets),
            "selected_target_count": len(targets),
            "deferred_target_count": len(deferred_targets),
            "precheck_unreachable_target_count": len(
                precheck_unreachable_target_ids
            ),
            "reachability_precheck_applied": reachability_precheck_applied,
            "litter_threshold": self.config.litter_threshold,
            "minimum_litter_observations": self.config.minimum_litter_observations,
            "exact_max_targets": self.config.route_exact_max_targets,
            "beam_width": None if exact_search else self.config.route_beam_width,
            "optimality": (
                "exact_dynamic_programming_over_extracted_targets_and_cached_astar_legs"
                if exact_search
                else "bounded_executable_objective_beam_heuristic"
            ),
            "beam_ranking": None if exact_search else (
                "partial_energy_wh_plus_time_priority_minus_discounted_service_reward"
            ),
            "expanded_states": expanded_states,
            "generated_branches": generated_branches,
            "maximum_frontier": maximum_frontier,
            "terminal_states": len(terminal or active),
            "astar_cache_entries": len(astar_cache),
        }
        for state in terminal or active:
            plan = RoutePlan(
                start=start,
                source_map_revision=self.grid.revision,
                source_map_lineage_id=self.grid.lineage_id,
                cleaning_radius_m=self.config.cleaning_radius_m,
                safety_envelope=self.safety_envelope.to_dict(),
                speed_profile=self._speed_profile_dict(),
                route_search=route_search,
                legs=list(state["legs"]),
                unreachable_target_ids=list(dict.fromkeys([
                    *precheck_unreachable_target_ids,
                    *state["remaining"],
                ])),
                deferred_targets=list(deferred_targets),
            )
            self._build_commands(plan)
            plan.optimization_score = (
                plan.estimated_energy_wh
                + self.config.time_priority_wh_per_s * plan.estimated_time_s
                - self.config.target_reward_weight * state["discounted_reward"]
            )
            serviced_count = len(targets) - len(state["remaining"])
            candidates.append((
                (-serviced_count, -state["serviced_score"], plan.optimization_score, plan.path_length_m),
                plan,
            ))
        return min(candidates, key=lambda item: item[0])[1]

    def apply_cleaning_feedback(
        self,
        plan: RoutePlan,
        reached_target_ids: Iterable[int],
        *,
        commit_id: str | None = None,
    ) -> list[dict]:
        """Commit clean results after the final drive/cleaner command is ACKed.

        Planning itself is side-effect free. The host calls this method only
        after MCU acknowledgement, preventing an issued-but-failed command from
        erasing litter evidence.
        """
        targets = {leg.target.target_id: leg.target for leg in plan.legs}
        if plan.source_map_lineage_id != self.grid.lineage_id:
            raise ValueError("cleaning feedback grid does not share the plan map lineage")
        if plan.cleaning_radius_m <= 0.0:
            raise ValueError("plan cleaning_radius_m must be positive")
        if not math.isclose(
            self.config.cleaning_radius_m,
            plan.cleaning_radius_m,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("cleaning feedback radius does not match the frozen plan")
        requested = sorted(set(int(target_id) for target_id in reached_target_ids))
        unknown = [target_id for target_id in requested if target_id not in targets]
        if unknown:
            raise ValueError(f"cleaning feedback contains unknown target ids: {unknown}")
        committed = []
        for target_id in requested:
            target = targets[target_id]
            cleared = self.grid.mark_litter_cleaned(
                (target.x_m, target.y_m),
                plan.cleaning_radius_m,
                maximum_source_revision=plan.source_map_revision,
                commit_id=(
                    f"{commit_id}:target:{target_id}" if commit_id is not None else None
                ),
            )
            committed.append({"target_id": target_id, "cleared_cells": cleared})
        return committed

    def _build_commands(self, plan: RoutePlan) -> None:
        yaw = plan.start.yaw_deg
        command_id = 0
        cleaner_enabled = False
        route_segment_id = 0

        def append(
            action: str,
            *,
            timeout_s: float = 2.0,
            requires_ack: bool = True,
            **payload,
        ) -> int:
            nonlocal command_id
            assigned_id = command_id
            plan.commands.append({
                "id": assigned_id,
                "action": action,
                "requires_ack": requires_ack,
                "timeout_s": round(float(timeout_s), 3),
                **payload,
            })
            command_id += 1
            return assigned_id

        for leg in plan.legs:
            last_cleaning_drive_command_id: int | None = None
            points = leg.waypoints_xy_m
            segment_pairs = list(zip(points, points[1:]))
            segment_lengths = [math.dist(a, b) for a, b in segment_pairs]
            suffix_lengths = [0.0] * len(segment_lengths)
            accumulated = 0.0
            for index in range(len(segment_lengths) - 1, -1, -1):
                suffix_lengths[index] = accumulated
                accumulated += segment_lengths[index]
            for segment_index, (a, b) in enumerate(segment_pairs):
                dx, dy = b[0] - a[0], b[1] - a[1]
                distance = math.hypot(dx, dy)
                if distance < 1e-6:
                    continue
                segment_yaw = math.degrees(math.atan2(dy, dx))
                turn = _angle_delta_deg(segment_yaw, yaw)
                if abs(turn) >= 2.0:
                    turn_time = abs(turn) / self.config.angular_speed_deg_s
                    append(
                        "turn",
                        timeout_s=1.0 + 2.0 * turn_time,
                        angle_deg=turn,
                        angular_speed_deg_s=self.config.angular_speed_deg_s,
                    )
                    plan.total_turn_deg += abs(turn)
                    plan.estimated_time_s += turn_time
                    plan.estimated_energy_wh += math.radians(abs(turn)) * self.config.turn_energy_wh_per_rad
                    plan.estimated_energy_wh += turn_time * self.config.idle_power_w / 3600.0
                    if cleaner_enabled:
                        plan.estimated_energy_wh += turn_time * self.config.cleaner_power_w / 3600.0
                remaining_after_segment = suffix_lengths[segment_index]
                cleaning_start_m = None
                if remaining_after_segment < self.config.clean_lead_m - 1e-12:
                    cleaning_distance_here = min(
                        distance,
                        self.config.clean_lead_m - remaining_after_segment,
                    )
                    cleaning_start_m = distance - cleaning_distance_here
                for drive_distance, cleaning, cautious, speed_zone, near_start_m in self._segment_drive_chunks(
                    a, b, cleaning_start_m=cleaning_start_m
                ):
                    if cleaning != cleaner_enabled:
                        cleaner_enabled = cleaning
                        append("set_cleaner", timeout_s=2.0, enabled=cleaner_enabled)
                    zone_speed = self.config.cautious_speed_mps if cautious else self.config.cruise_speed_mps
                    speed = min(zone_speed, self.config.cleaning_speed_mps) if cleaning else zone_speed
                    duration = drive_distance / speed
                    drive_command_id = append(
                        "drive",
                        timeout_s=1.0 + 2.0 * duration,
                        distance_m=drive_distance,
                        speed_mps=speed,
                        cleaning=cleaner_enabled,
                        speed_zone=speed_zone,
                        route_segment_index=route_segment_id,
                        near_obstacle_start_m=near_start_m,
                    )
                    if cleaner_enabled:
                        last_cleaning_drive_command_id = drive_command_id
                    plan.path_length_m += drive_distance
                    plan.estimated_time_s += duration
                    plan.estimated_energy_wh += drive_distance * self.config.drive_energy_wh_per_m
                    plan.estimated_energy_wh += duration * self.config.idle_power_w / 3600.0
                    if cleaner_enabled:
                        plan.estimated_energy_wh += duration * self.config.cleaner_power_w / 3600.0
                yaw = segment_yaw
                route_segment_id += 1
            append(
                "target_reached",
                timeout_s=0.0,
                requires_ack=False,
                target_id=leg.target.target_id,
                clean_score=leg.target.score,
                ack_after_command_id=(
                    last_cleaning_drive_command_id
                    if last_cleaning_drive_command_id is not None
                    else -1
                ),
                ack_after_action="drive",
                commit_eligible=last_cleaning_drive_command_id is not None,
            )
            if cleaner_enabled:
                cleaner_enabled = False
                append("set_cleaner", timeout_s=2.0, enabled=False)
        append("stop", timeout_s=2.0)
        plan.plan_id = plan.computed_plan_id()

    def render_plan(self, plan: RoutePlan, path: str, scale: int = 2) -> None:
        base_path = Path(path).with_suffix(".base.png")
        self.grid.render(str(base_path))
        image = Image.open(base_path).convert("RGB").resize((self.grid.cols * scale, self.grid.rows * scale), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(image)
        for leg in plan.legs:
            points = [(col * scale + scale // 2, row * scale + scale // 2) for row, col in leg.cells]
            if len(points) >= 2:
                draw.line(points, fill=(40, 120, 245), width=max(2, scale * 2))
            row, col = leg.target.row, leg.target.col
            radius = max(4, scale * 3)
            center = (col * scale + scale // 2, row * scale + scale // 2)
            draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), outline=(20, 220, 100), width=max(2, scale))
        start_cell = self.grid.world_to_cell(plan.start.x_m, plan.start.y_m)
        if start_cell:
            row, col = start_cell
            center = (col * scale + scale // 2, row * scale + scale // 2)
            radius = max(4, scale * 3)
            draw.rectangle((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius), fill=(250, 220, 45))
        image.save(path)
        base_path.unlink(missing_ok=True)
