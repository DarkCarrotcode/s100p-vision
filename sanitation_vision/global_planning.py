from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping

from .tiled_mapping import GlobalLitterRegion, TiledSemanticMap


@dataclass(frozen=True)
class GlobalServiceSchedulerConfig:
    litter_threshold: float = 0.40
    minimum_litter_observations: int = 2
    local_window_size_m: float = 40.0
    cruise_speed_mps: float = 1.20
    drive_energy_wh_per_m: float = 0.75
    time_priority_wh_per_s: float = 0.02
    target_reward_weight: float = 0.40
    maximum_reported_regions: int = 100
    provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)


class GlobalServiceScheduler:
    """Choose the next confirmed-litter service window.

    This scheduler does not invent a collision-free global path.  Production
    decisions require costs from a qualified global navigation planner.  A
    Euclidean lower-bound mode exists only for deterministic development tests.
    """

    schema = "sanitation-global-service-dispatch/1"
    identity_schema = "sanitation-global-service-dispatch-identity/1"

    def __init__(
        self,
        atlas: TiledSemanticMap,
        config: GlobalServiceSchedulerConfig | None = None,
    ) -> None:
        self.atlas = atlas
        self.config = config or GlobalServiceSchedulerConfig()
        numeric_positive = {
            "litter_threshold": self.config.litter_threshold,
            "local_window_size_m": self.config.local_window_size_m,
            "cruise_speed_mps": self.config.cruise_speed_mps,
            "drive_energy_wh_per_m": self.config.drive_energy_wh_per_m,
        }
        for name, value in numeric_positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name, value in (
            ("time_priority_wh_per_s", self.config.time_priority_wh_per_s),
            ("target_reward_weight", self.config.target_reward_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.config.minimum_litter_observations < 1:
            raise ValueError("minimum_litter_observations must be at least one")
        if self.config.maximum_reported_regions < 1:
            raise ValueError("maximum_reported_regions must be at least one")

    @staticmethod
    def _validate_start(start_xy_m: tuple[float, float]) -> tuple[float, float]:
        start = (float(start_xy_m[0]), float(start_xy_m[1]))
        if not all(math.isfinite(value) for value in start):
            raise ValueError("global service start coordinates must be finite")
        return start

    @staticmethod
    def _validate_navigation_binding(
        provenance: Mapping[str, Any],
        start: tuple[float, float],
        *,
        required: bool,
    ) -> None:
        bound_start = provenance.get("start_xy_m")
        if bound_start is None:
            if required:
                raise ValueError("target_vehicle navigation provenance must bind start_xy_m")
        else:
            if not isinstance(bound_start, (list, tuple)) or len(bound_start) != 2:
                raise ValueError("navigation provenance start_xy_m must contain two coordinates")
            try:
                parsed_start = (float(bound_start[0]), float(bound_start[1]))
            except (TypeError, ValueError) as exc:
                raise ValueError("navigation provenance start_xy_m must be numeric") from exc
            if not all(math.isfinite(value) for value in parsed_start):
                raise ValueError("navigation provenance start_xy_m must be finite")
            if any(abs(actual - expected) > 1e-6 for actual, expected in zip(parsed_start, start)):
                raise ValueError("navigation provenance start_xy_m does not match dispatch start")

        if required:
            report_sha256 = provenance.get("report_sha256")
            if not (
                isinstance(report_sha256, str)
                and len(report_sha256) == 64
                and all(character in "0123456789abcdef" for character in report_sha256)
            ):
                raise ValueError(
                    "target_vehicle navigation provenance requires a lowercase SHA-256 report hash"
                )
            planner = provenance.get("planner")
            if not isinstance(planner, str) or not planner.strip():
                raise ValueError("target_vehicle navigation provenance requires a planner name")
            if provenance.get("identity_schema") != "sanitation-global-navigation-costs-identity/1":
                raise ValueError("target_vehicle navigation provenance requires the current report identity schema")
            report_id = provenance.get("report_id")
            if not (
                isinstance(report_id, str)
                and len(report_id) == 16
                and all(character in "0123456789abcdef" for character in report_id)
            ):
                raise ValueError("target_vehicle navigation provenance requires a valid report_id")
            if (
                provenance.get("acceptance_identity_schema")
                != "sanitation-global-navigation-acceptance-identity/1"
            ):
                raise ValueError(
                    "target_vehicle navigation provenance requires independent acceptance"
                )
            acceptance_id = provenance.get("acceptance_id")
            if not (
                isinstance(acceptance_id, str)
                and len(acceptance_id) == 16
                and all(character in "0123456789abcdef" for character in acceptance_id)
            ):
                raise ValueError("target_vehicle navigation provenance requires a valid acceptance_id")
            acceptance_sha256 = provenance.get("acceptance_report_sha256")
            if not (
                isinstance(acceptance_sha256, str)
                and len(acceptance_sha256) == 64
                and all(character in "0123456789abcdef" for character in acceptance_sha256)
            ):
                raise ValueError(
                    "target_vehicle navigation provenance requires an acceptance report SHA-256"
                )
            if provenance.get("acceptance_qualified_for_target_vehicle") is not True:
                raise ValueError(
                    "target_vehicle navigation acceptance is not qualified for the target vehicle"
                )
            safety_sha256 = provenance.get("safety_envelope_sha256")
            if not (
                isinstance(safety_sha256, str)
                and len(safety_sha256) == 64
                and all(character in "0123456789abcdef" for character in safety_sha256)
            ):
                raise ValueError(
                    "target_vehicle navigation provenance requires a qualified safety envelope"
                )
            for name in (
                "required_static_clearance_m",
                "required_dynamic_clearance_m",
            ):
                value = provenance.get(name)
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                    raise ValueError(
                        f"target_vehicle navigation provenance has invalid {name}"
                    )

    def regions(self) -> list[GlobalLitterRegion]:
        return self.atlas.confirmed_litter_regions(
            litter_threshold=self.config.litter_threshold,
            minimum_litter_observations=self.config.minimum_litter_observations,
        )

    @classmethod
    def computed_decision_id(cls, report: Mapping[str, Any]) -> str:
        payload = dict(report)
        payload.pop("decision_id", None)
        return hashlib.sha256(json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()[:16]

    @classmethod
    def verify_decision_id(cls, report: Mapping[str, Any]) -> None:
        if report.get("decision_identity_schema") != cls.identity_schema:
            raise ValueError("global service decision lacks the current identity schema")
        expected = cls.computed_decision_id(report)
        if report.get("decision_id") != expected:
            raise ValueError("global service decision_id does not match its content")

    def dispatch(
        self,
        start_xy_m: tuple[float, float],
        *,
        navigation_costs_m: Mapping[str, float | None] | None = None,
        navigation_provenance: Mapping[str, Any] | None = None,
        allow_euclidean_development: bool = False,
        evidence_scope: str = "development",
    ) -> dict:
        if evidence_scope not in {"development", "target_vehicle"}:
            raise ValueError("evidence_scope must be development or target_vehicle")
        start = self._validate_start(start_xy_m)
        regions = self.regions()
        region_by_id = {region.region_id: region for region in regions}
        if navigation_costs_m is None:
            if evidence_scope == "target_vehicle" or not allow_euclidean_development:
                raise ValueError(
                    "global dispatch requires navigation costs; Euclidean estimates are development-only"
                )
            costs = {
                region.region_id: math.dist(start, region.centroid_xy_m)
                for region in regions
            }
            cost_source = "euclidean_lower_bound_development_only"
            provenance = {
                "qualified": False,
                "evidence_scope": "development",
                "source": "straight_line_lower_bound_without_obstacle_validation",
            }
        else:
            costs = dict(navigation_costs_m)
            unknown = sorted(set(costs) - set(region_by_id))
            if unknown:
                raise ValueError(f"navigation costs contain stale or unknown region ids: {unknown}")
            provenance = dict(navigation_provenance or {})
            cost_source = "external_global_navigation_planner"
            if evidence_scope == "target_vehicle":
                if not (
                    provenance.get("qualified") is True
                    and provenance.get("evidence_scope") == "target_vehicle"
                    and provenance.get("paths_safety_validated") is True
                    and provenance.get("atlas_lineage_id") == self.atlas.lineage_id
                    and int(provenance.get("atlas_revision", -1)) == self.atlas.revision
                ):
                    raise ValueError(
                        "target_vehicle global dispatch requires qualified, safety-validated navigation provenance bound to this atlas"
                    )
            self._validate_navigation_binding(
                provenance,
                start,
                required=evidence_scope == "target_vehicle",
            )

        rows = []
        for region in regions:
            euclidean = math.dist(start, region.centroid_xy_m)
            raw_cost = costs.get(region.region_id)
            if raw_cost is None:
                rows.append({
                    **region.to_dict(),
                    "status": "navigation_cost_unavailable",
                    "euclidean_distance_m": euclidean,
                    "navigation_cost_m": None,
                    "estimated_travel_time_s": None,
                    "estimated_drive_energy_wh": None,
                    "dispatch_objective": None,
                })
                continue
            navigation_cost = float(raw_cost)
            if not math.isfinite(navigation_cost) or navigation_cost < 0.0:
                raise ValueError(f"navigation cost must be nonnegative and finite: {region.region_id}")
            tolerance = self.atlas.resolution_m * math.sqrt(2.0)
            if navigation_cost + tolerance < euclidean:
                raise ValueError(
                    f"navigation cost is shorter than the Euclidean lower bound: {region.region_id}"
                )
            travel_time = navigation_cost / self.config.cruise_speed_mps
            drive_energy = navigation_cost * self.config.drive_energy_wh_per_m
            objective = (
                drive_energy
                + self.config.time_priority_wh_per_s * travel_time
                - self.config.target_reward_weight * math.log1p(region.total_score)
            )
            rows.append({
                **region.to_dict(),
                "status": "reachable_cost_available",
                "euclidean_distance_m": euclidean,
                "navigation_cost_m": navigation_cost,
                "estimated_travel_time_s": travel_time,
                "estimated_drive_energy_wh": drive_energy,
                "dispatch_objective": objective,
            })
        reachable = [row for row in rows if row["status"] == "reachable_cost_available"]
        reachable.sort(key=lambda row: (
            row["dispatch_objective"],
            row["navigation_cost_m"],
            row["region_id"],
        ))
        unavailable = sorted(
            (row for row in rows if row["status"] != "reachable_cost_available"),
            key=lambda row: (-row["total_score"], row["region_id"]),
        )
        selected = None
        selected_window = None
        if reachable:
            selected = dict(reachable[0])
            window = self.atlas.extract_window(
                tuple(selected["centroid_xy_m"]),
                width_m=self.config.local_window_size_m,
                height_m=self.config.local_window_size_m,
            )
            selected_window = {
                "center_xy_m": selected["centroid_xy_m"],
                "bounds_xy_m": list(window.bounds_xy_m),
                "observed_area_m2": window.observed_area_m2,
                "start_inside_window": (
                    window.bounds_xy_m[0] <= start[0] < window.bounds_xy_m[2]
                    and window.bounds_xy_m[1] <= start[1] < window.bounds_xy_m[3]
                ),
                "requires_local_safety_plan_after_navigation": True,
            }
        report = {
            "schema": self.schema,
            "decision_identity_schema": self.identity_schema,
            "evidence_scope": evidence_scope,
            "atlas": {
                "lineage_id": self.atlas.lineage_id,
                "revision": self.atlas.revision,
                "timestamp_s": self.atlas.timestamp_s,
            },
            "start_xy_m": list(start),
            "cost_source": cost_source,
            "navigation_provenance": provenance,
            "config": asdict(self.config),
            "summary": {
                "confirmed_region_count": len(regions),
                "reachable_region_count": len(reachable),
                "unavailable_region_count": len(unavailable),
                "selected_region_id": None if selected is None else selected["region_id"],
            },
            "selected_region": selected,
            "selected_service_window": selected_window,
            "ranked_regions": (reachable + unavailable)[: self.config.maximum_reported_regions],
            "motion_authorized": False,
            "next_required_stage": (
                "no_confirmed_litter_regions"
                if not regions
                else "obtain_global_navigation_costs"
                if not reachable
                else "navigate_to_service_window_then_run_local_safety_planner"
            ),
        }
        report["decision_id"] = self.computed_decision_id(report)
        return report
