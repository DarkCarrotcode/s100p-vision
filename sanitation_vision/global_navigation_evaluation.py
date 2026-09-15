from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping

import numpy as np
from scipy.ndimage import distance_transform_edt

from .global_navigation import AtlasGridNavigationPlanner
from .tiled_mapping import TiledSemanticMap


@dataclass(frozen=True)
class GlobalNavigationAcceptanceConfig:
    obstacle_probability: float = 0.62
    required_static_clearance_m: float = 0.60
    required_dynamic_clearance_m: float = 1.00
    sample_spacing_m: float | None = None
    start_tolerance_m: float = 0.20
    endpoint_tolerance_m: float = 0.20
    maximum_goal_offset_m: float = 2.00
    length_tolerance_m: float = 0.05
    maximum_timestamp_delta_s: float = 0.05
    maximum_path_records: int = 100
    maximum_waypoints_per_path: int = 10_000
    maximum_total_waypoints: int = 50_000
    maximum_samples_per_path: int = 100_000
    maximum_total_samples: int = 250_000
    maximum_truth_window_cells: int = 2_500_000
    require_observed_truth: bool = True
    evidence_scope: str = "development"
    navigation_report_sha256: str = ""
    truth_manifest_sha256: str = ""
    truth_provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)


class GlobalNavigationAcceptance:
    schema = "sanitation-global-navigation-acceptance/1"
    identity_schema = "sanitation-global-navigation-acceptance-identity/1"

    @classmethod
    def computed_acceptance_id(cls, report: Mapping[str, Any]) -> str:
        payload = dict(report)
        payload.pop("acceptance_id", None)
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    @classmethod
    def verify_acceptance_id(cls, report: Mapping[str, Any]) -> None:
        if report.get("identity_schema") != cls.identity_schema:
            raise ValueError("global navigation acceptance lacks the current identity schema")
        if report.get("acceptance_id") != cls.computed_acceptance_id(report):
            raise ValueError("global navigation acceptance_id does not match its content")


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_config(config: GlobalNavigationAcceptanceConfig) -> None:
    if config.evidence_scope not in {"development", "target_vehicle"}:
        raise ValueError("evidence_scope must be development or target_vehicle")
    if not (
        math.isfinite(config.obstacle_probability)
        and 0.0 < config.obstacle_probability < 1.0
    ):
        raise ValueError("obstacle_probability must be finite and in (0, 1)")
    for name in (
        "required_static_clearance_m",
        "required_dynamic_clearance_m",
        "start_tolerance_m",
        "endpoint_tolerance_m",
        "maximum_goal_offset_m",
        "length_tolerance_m",
        "maximum_timestamp_delta_s",
    ):
        value = float(getattr(config, name))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be nonnegative and finite")
    if config.sample_spacing_m is not None and (
        not math.isfinite(config.sample_spacing_m) or config.sample_spacing_m <= 0.0
    ):
        raise ValueError("sample_spacing_m must be positive and finite")
    for name in (
        "maximum_path_records",
        "maximum_waypoints_per_path",
        "maximum_total_waypoints",
        "maximum_samples_per_path",
        "maximum_total_samples",
        "maximum_truth_window_cells",
    ):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.maximum_total_waypoints < config.maximum_waypoints_per_path:
        raise ValueError(
            "maximum_total_waypoints must be at least maximum_waypoints_per_path"
        )
    if config.maximum_total_samples < config.maximum_samples_per_path:
        raise ValueError(
            "maximum_total_samples must be at least maximum_samples_per_path"
        )
    if not _is_sha256(config.navigation_report_sha256):
        raise ValueError("navigation_report_sha256 must be a lowercase SHA-256")
    if not _is_sha256(config.truth_manifest_sha256):
        raise ValueError("truth_manifest_sha256 must be a lowercase SHA-256")


def _target_evidence_checks(
    navigation: Mapping[str, Any],
    truth_atlas: TiledSemanticMap,
    config: GlobalNavigationAcceptanceConfig,
) -> dict[str, bool]:
    provenance = navigation.get("provenance", {})
    truth = dict(config.truth_provenance)
    navigation_qualified = (
        isinstance(provenance, Mapping)
        and provenance.get("qualified") is True
        and provenance.get("evidence_scope") == "target_vehicle"
        and isinstance(provenance.get("planner"), str)
        and bool(provenance.get("planner", "").strip())
        and _is_sha256(provenance.get("atlas_manifest_sha256"))
    )
    truth_qualified = (
        truth.get("schema") == "sanitation-global-navigation-truth/1"
        and truth.get("evidence_scope") == "target_vehicle"
        and truth.get("qualified") is True
        and truth.get("independent_of_planning_map") is True
        and truth.get("coordinate_frame") == "map"
        and isinstance(truth.get("source"), str)
        and bool(truth.get("source", "").strip())
        and truth.get("artifact_sha256") == config.truth_manifest_sha256
        and _is_sha256(truth.get("report_sha256"))
    )
    independent_artifact = (
        config.navigation_report_sha256 != config.truth_manifest_sha256
        and _is_sha256(provenance.get("atlas_manifest_sha256"))
        and provenance.get("atlas_manifest_sha256") != config.truth_manifest_sha256
        and navigation.get("atlas_lineage_id") != truth_atlas.lineage_id
    )
    nav_timestamp = navigation.get("atlas_timestamp_s")
    truth_timestamp = truth_atlas.timestamp_s
    timestamp_synchronized = (
        nav_timestamp is not None
        and truth_timestamp is not None
        and math.isfinite(float(nav_timestamp))
        and math.isfinite(float(truth_timestamp))
        and abs(float(nav_timestamp) - float(truth_timestamp))
        <= config.maximum_timestamp_delta_s
    )
    search = navigation.get("search", {})
    search_complete = (
        isinstance(search, Mapping)
        and search.get("truncated") is False
        and search.get("search_complete", search.get("all_candidate_cells_resolved")) is True
    )
    return {
        "navigation_planner_qualified": navigation_qualified,
        "truth_source_qualified_and_independent": truth_qualified,
        "truth_artifact_distinct_from_planning_inputs": independent_artifact,
        "navigation_and_truth_timestamp_synchronized": timestamp_synchronized,
        "navigation_search_complete": search_complete,
    }


def evaluate_global_navigation(
    navigation: Mapping[str, Any],
    truth_atlas: TiledSemanticMap,
    config: GlobalNavigationAcceptanceConfig,
) -> dict:
    _validate_config(config)
    AtlasGridNavigationPlanner.verify_report_id(navigation)
    if navigation.get("schema") != AtlasGridNavigationPlanner.schema:
        raise ValueError("unsupported global navigation report schema")
    costs = navigation.get("costs_m")
    paths = navigation.get("paths")
    if not isinstance(costs, Mapping) or not isinstance(paths, Mapping):
        raise ValueError("navigation report requires costs_m and paths objects")
    if len(paths) > config.maximum_path_records or len(costs) > config.maximum_path_records:
        raise ValueError(
            f"navigation report has {max(len(paths), len(costs))} path records, exceeding "
            f"maximum_path_records={config.maximum_path_records}"
        )
    if set(costs) != set(paths):
        raise ValueError("navigation costs_m and paths region ids differ")
    total_waypoints = 0
    for region_id, raw in paths.items():
        if not isinstance(raw, Mapping):
            continue
        waypoints = raw.get("waypoints_xy_m", [])
        if not isinstance(waypoints, list):
            continue
        waypoint_count = len(waypoints)
        if waypoint_count > config.maximum_waypoints_per_path:
            raise ValueError(
                f"{region_id}: path has {waypoint_count} waypoints, exceeding "
                "maximum_waypoints_per_path="
                f"{config.maximum_waypoints_per_path}"
            )
        total_waypoints += waypoint_count
        if total_waypoints > config.maximum_total_waypoints:
            raise ValueError(
                f"navigation report has more than {config.maximum_total_waypoints} "
                "total waypoints"
            )
    window_payload = navigation.get("window")
    if not isinstance(window_payload, Mapping):
        raise ValueError("navigation report lacks window geometry")
    bounds = window_payload.get("bounds_xy_m")
    if not isinstance(bounds, list) or len(bounds) != 4:
        raise ValueError("navigation window bounds_xy_m must contain four values")
    bounds = [float(value) for value in bounds]
    if not all(math.isfinite(value) for value in bounds):
        raise ValueError("navigation window bounds must be finite")
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("navigation window bounds are invalid")
    reported_resolution = float(window_payload.get("resolution_m", math.nan))
    if not math.isclose(
        reported_resolution,
        truth_atlas.resolution_m,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("navigation and truth atlas resolutions differ")

    halo = max(
        config.required_static_clearance_m,
        config.required_dynamic_clearance_m,
        truth_atlas.resolution_m,
    ) + truth_atlas.resolution_m
    center = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
    truth_width_m = (bounds[2] - bounds[0]) + 2.0 * halo
    truth_height_m = (bounds[3] - bounds[1]) + 2.0 * halo
    if not math.isfinite(truth_width_m) or not math.isfinite(truth_height_m):
        raise ValueError("navigation bounds produce a non-finite truth window")
    truth_cols = int(math.ceil(truth_width_m / truth_atlas.resolution_m))
    truth_rows = int(math.ceil(truth_height_m / truth_atlas.resolution_m))
    truth_window_cells = truth_rows * truth_cols
    if truth_window_cells > config.maximum_truth_window_cells:
        raise ValueError(
            f"truth window has {truth_window_cells} cells, exceeding "
            f"maximum_truth_window_cells={config.maximum_truth_window_cells}"
        )
    truth_window = truth_atlas.extract_window(
        center,
        width_m=truth_width_m,
        height_m=truth_height_m,
    )
    static_mask = (
        truth_window.grid.probabilities(False) >= config.obstacle_probability
    )
    dynamic_mask = (
        truth_window.grid.probabilities(True) >= config.obstacle_probability
    )
    resolution = truth_window.grid.config.resolution_m
    obstacle_half_diagonal = resolution * math.sqrt(2.0) / 2.0
    static_distance = (
        distance_transform_edt(~static_mask, sampling=resolution)
        if np.any(static_mask)
        else np.full(static_mask.shape, np.inf, dtype=np.float64)
    )
    dynamic_distance = (
        distance_transform_edt(~dynamic_mask, sampling=resolution)
        if np.any(dynamic_mask)
        else np.full(dynamic_mask.shape, np.inf, dtype=np.float64)
    )
    spacing = config.sample_spacing_m or resolution / 2.0
    if spacing > resolution / 2.0 + 1e-12:
        raise ValueError("sample_spacing_m must not exceed half the truth resolution")

    start = navigation.get("start_xy_m")
    if not isinstance(start, list) or len(start) != 2:
        raise ValueError("navigation start_xy_m must contain two values")
    start_xy = (float(start[0]), float(start[1]))
    if not all(math.isfinite(value) for value in start_xy):
        raise ValueError("navigation start must be finite")

    path_reports: dict[str, dict] = {}
    structural_errors: list[str] = []
    aggregate = {
        "reachable_path_count": 0,
        "unavailable_path_count": 0,
        "sample_count": 0,
        "outside_truth_count": 0,
        "unobserved_truth_count": 0,
        "static_clearance_violations": 0,
        "dynamic_clearance_violations": 0,
    }
    for region_id in sorted(paths):
        raw = paths[region_id]
        if not isinstance(raw, Mapping):
            structural_errors.append(f"{region_id}: path record is not an object")
            continue
        status = raw.get("status")
        allowed_statuses = {
            "reachable",
            "reachable_search_truncated",
            "unreachable",
            "search_truncated",
            "no_safe_goal_candidates",
        }
        if status not in allowed_statuses:
            structural_errors.append(f"{region_id}: unsupported path status {status!r}")
            continue
        cost = costs[region_id]
        reachable = status in {"reachable", "reachable_search_truncated"}
        if not reachable:
            aggregate["unavailable_path_count"] += 1
            valid_empty = cost is None and not raw.get("waypoints_xy_m", [])
            if not valid_empty:
                structural_errors.append(
                    f"{region_id}: unavailable path has a cost or waypoints"
                )
            path_reports[region_id] = {
                "status": status,
                "reachable": False,
                "unavailable_record_valid": valid_empty,
                "evaluated": False,
                "passed": valid_empty,
            }
            continue

        aggregate["reachable_path_count"] += 1
        try:
            route_length = float(raw["route_length_m"])
            cost_value = float(cost)
            endpoint_offset = float(raw["endpoint_to_centroid_m"])
            endpoint_xy = tuple(float(value) for value in raw["endpoint_xy_m"])
            region_centroid_xy = tuple(
                float(value) for value in raw["region_centroid_xy_m"]
            )
            points = [
                tuple(float(value) for value in point)
                for point in raw["waypoints_xy_m"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            structural_errors.append(f"{region_id}: invalid reachable path: {exc}")
            continue
        numeric = (
            route_length,
            cost_value,
            endpoint_offset,
            *endpoint_xy,
            *region_centroid_xy,
        )
        if len(endpoint_xy) != 2 or len(region_centroid_xy) != 2:
            structural_errors.append(
                f"{region_id}: endpoint or region centroid must contain two coordinates"
            )
            continue
        if not all(math.isfinite(value) for value in numeric) or not points:
            structural_errors.append(f"{region_id}: reachable path has non-finite or empty data")
            continue
        if any(len(point) != 2 or not all(math.isfinite(value) for value in point) for point in points):
            structural_errors.append(f"{region_id}: waypoint coordinates are invalid")
            continue

        geometric_length = 0.0
        segment_subdivisions: list[int] = []
        sample_count = 1
        for left, right in zip(points, points[1:]):
            segment_length = math.dist(left, right)
            if not math.isfinite(segment_length):
                structural_errors.append(
                    f"{region_id}: waypoint segment length is not finite"
                )
                segment_subdivisions = []
                break
            geometric_length += segment_length
            subdivisions = max(1, int(math.ceil(segment_length / spacing)))
            if sample_count + subdivisions > config.maximum_samples_per_path:
                raise ValueError(
                    f"{region_id}: sampled path would exceed "
                    f"maximum_samples_per_path={config.maximum_samples_per_path}"
                )
            sample_count += subdivisions
            segment_subdivisions.append(subdivisions)
        if len(segment_subdivisions) != max(0, len(points) - 1):
            continue
        if aggregate["sample_count"] + sample_count > config.maximum_total_samples:
            raise ValueError(
                "navigation report sampled paths would exceed "
                f"maximum_total_samples={config.maximum_total_samples}"
            )
        aggregate["sample_count"] += sample_count
        outside = 0
        unobserved = 0
        static_violations = 0
        dynamic_violations = 0
        minimum_static = math.inf
        minimum_dynamic = math.inf
        def sampled_points():
            yield points[0]
            for (left, right), subdivisions in zip(
                zip(points, points[1:]), segment_subdivisions
            ):
                for index in range(1, subdivisions + 1):
                    fraction = index / subdivisions
                    yield (
                        left[0] + (right[0] - left[0]) * fraction,
                        left[1] + (right[1] - left[1]) * fraction,
                    )

        for point in sampled_points():
            cell = truth_window.grid.world_to_cell(*point)
            if cell is None:
                outside += 1
                continue
            row, col = cell
            if not truth_window.observed_mask[row, col]:
                unobserved += 1
            cell_center = truth_window.grid.cell_to_world(row, col)
            point_offset = math.dist(point, cell_center)
            static_clearance = max(
                0.0,
                float(static_distance[row, col])
                - obstacle_half_diagonal
                - point_offset
                - spacing / 2.0,
            )
            dynamic_clearance = max(
                0.0,
                float(dynamic_distance[row, col])
                - obstacle_half_diagonal
                - point_offset
                - spacing / 2.0,
            )
            minimum_static = min(minimum_static, static_clearance)
            minimum_dynamic = min(minimum_dynamic, dynamic_clearance)
            if static_clearance + 1e-9 < config.required_static_clearance_m:
                static_violations += 1
            if dynamic_clearance + 1e-9 < config.required_dynamic_clearance_m:
                dynamic_violations += 1
        aggregate["outside_truth_count"] += outside
        aggregate["unobserved_truth_count"] += unobserved
        aggregate["static_clearance_violations"] += static_violations
        aggregate["dynamic_clearance_violations"] += dynamic_violations

        start_error = math.dist(start_xy, points[0])
        endpoint_error = math.dist(endpoint_xy, points[-1])
        recomputed_endpoint_offset = math.dist(endpoint_xy, region_centroid_xy)
        endpoint_offset_error = abs(endpoint_offset - recomputed_endpoint_offset)
        expected_route_length = geometric_length + endpoint_offset
        length_error = abs(route_length - expected_route_length)
        cost_error = abs(cost_value - route_length)
        checks = {
            "starts_at_reported_pose": start_error <= config.start_tolerance_m,
            "ends_at_reported_endpoint": endpoint_error <= config.endpoint_tolerance_m,
            "endpoint_offset_consistent": endpoint_offset_error <= config.length_tolerance_m,
            "endpoint_within_goal_tolerance": (
                recomputed_endpoint_offset <= config.maximum_goal_offset_m
            ),
            "route_length_consistent": length_error <= config.length_tolerance_m,
            "cost_matches_route_length": cost_error <= config.length_tolerance_m,
            "inside_truth_atlas": outside == 0,
            "truth_fully_observed": not config.require_observed_truth or unobserved == 0,
            "static_clearance_satisfied": static_violations == 0,
            "dynamic_clearance_satisfied": dynamic_violations == 0,
            "search_not_truncated": status == "reachable",
        }
        path_reports[region_id] = {
            "status": status,
            "reachable": True,
            "evaluated": True,
            "sample_count": sample_count,
            "geometric_path_length_m": geometric_length,
            "endpoint_to_centroid_m": endpoint_offset,
            "expected_route_length_m": expected_route_length,
            "reported_route_length_m": route_length,
            "length_error_m": length_error,
            "cost_error_m": cost_error,
            "start_error_m": start_error,
            "endpoint_error_m": endpoint_error,
            "reported_endpoint_to_centroid_m": endpoint_offset,
            "recomputed_endpoint_to_centroid_m": recomputed_endpoint_offset,
            "endpoint_offset_error_m": endpoint_offset_error,
            "minimum_static_clearance_lower_bound_m": (
                None if math.isinf(minimum_static) else minimum_static
            ),
            "minimum_dynamic_clearance_lower_bound_m": (
                None if math.isinf(minimum_dynamic) else minimum_dynamic
            ),
            "outside_truth_count": outside,
            "unobserved_truth_count": unobserved,
            "static_clearance_violations": static_violations,
            "dynamic_clearance_violations": dynamic_violations,
            "checks": checks,
            "passed": all(checks.values()),
        }

    path_records_complete = len(path_reports) == len(paths) and not structural_errors
    all_paths_pass = path_records_complete and all(
        item.get("passed") is True for item in path_reports.values()
    )
    target_checks = _target_evidence_checks(navigation, truth_atlas, config)
    target_checks["at_least_one_reachable_path_evaluated"] = (
        aggregate["reachable_path_count"] > 0
    )
    if config.evidence_scope == "development":
        target_evidence_passed = False
        passed = all_paths_pass
    else:
        target_evidence_passed = all(target_checks.values())
        passed = all_paths_pass and target_evidence_passed
    report = {
        "schema": GlobalNavigationAcceptance.schema,
        "identity_schema": GlobalNavigationAcceptance.identity_schema,
        "evidence_scope": config.evidence_scope,
        "navigation": {
            "schema": navigation["schema"],
            "identity_schema": navigation["identity_schema"],
            "report_id": navigation["report_id"],
            "report_sha256": config.navigation_report_sha256,
            "atlas_lineage_id": navigation.get("atlas_lineage_id"),
            "atlas_revision": navigation.get("atlas_revision"),
            "atlas_timestamp_s": navigation.get("atlas_timestamp_s"),
        },
        "truth": {
            "atlas_lineage_id": truth_atlas.lineage_id,
            "atlas_revision": truth_atlas.revision,
            "atlas_timestamp_s": truth_atlas.timestamp_s,
            "manifest_sha256": config.truth_manifest_sha256,
            "evaluation_window_cells": truth_window_cells,
            "provenance": dict(config.truth_provenance),
        },
        "config": asdict(config),
        "aggregate": aggregate,
        "paths": path_reports,
        "structural_errors": structural_errors,
        "checks": {
            "navigation_report_identity_valid": True,
            "path_records_complete": path_records_complete,
            "all_reachable_paths_pass_independent_geometry": all_paths_pass,
            **target_checks,
            "target_vehicle_evidence_passed": target_evidence_passed,
        },
        "passed": passed,
        "qualified_for_target_vehicle": (
            config.evidence_scope == "target_vehicle" and passed
        ),
        "scope": (
            "Continuous path sampling against a separately supplied truth atlas; "
            "development same-map use is only a software smoke test."
        ),
    }
    report["acceptance_id"] = GlobalNavigationAcceptance.computed_acceptance_id(report)
    return report
