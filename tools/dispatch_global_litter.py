#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sanitation_vision.global_planning import (
    GlobalServiceScheduler,
    GlobalServiceSchedulerConfig,
)
from sanitation_vision.global_navigation import AtlasGridNavigationPlanner
from sanitation_vision.global_navigation_evaluation import (
    GlobalNavigationAcceptance,
    GlobalNavigationAcceptanceConfig,
)
from sanitation_vision.safety import SpatialSafetyEnvelope
from sanitation_vision.tiled_mapping import TiledSemanticMap


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def computed_route_handoff_id(handoff: dict) -> str:
    payload = dict(handoff)
    payload.pop("route_handoff_id", None)
    return hashlib.sha256(json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()[:16]


def validate_navigation_region_bindings(
    payload: dict,
    scheduler: GlobalServiceScheduler,
) -> None:
    costs = payload.get("costs_m")
    paths = payload.get("paths")
    if not isinstance(costs, dict) or not isinstance(paths, dict):
        raise ValueError("navigation-cost report requires costs_m and paths objects")
    if set(costs) != set(paths):
        raise ValueError("navigation-cost report costs_m and paths region ids differ")

    current_regions = {region.region_id: region for region in scheduler.regions()}
    unknown = sorted(set(paths) - set(current_regions))
    if unknown:
        raise ValueError(
            f"navigation-cost report contains stale or unknown region ids: {unknown}"
        )
    for region_id, path in paths.items():
        if not isinstance(path, dict):
            raise ValueError(f"navigation path record is not an object: {region_id}")
        centroid = path.get("region_centroid_xy_m")
        if not isinstance(centroid, list) or len(centroid) != 2:
            raise ValueError(
                f"navigation path lacks a two-coordinate region centroid: {region_id}"
            )
        try:
            reported = (float(centroid[0]), float(centroid[1]))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"navigation path region centroid must be numeric: {region_id}"
            ) from exc
        if not all(math.isfinite(value) for value in reported):
            raise ValueError(
                f"navigation path region centroid must be finite: {region_id}"
            )
        expected = current_regions[region_id].centroid_xy_m
        if any(
            abs(actual - target) > 1e-6
            for actual, target in zip(reported, expected)
        ):
            raise ValueError(
                f"navigation path region centroid does not match current atlas: {region_id}"
            )
        status = path.get("status")
        reachable = status in {"reachable", "reachable_search_truncated"}
        waypoints = path.get("waypoints_xy_m")
        cost = costs[region_id]
        if cost is None:
            if reachable or waypoints:
                raise ValueError(
                    f"navigation path reachability disagrees with null cost: {region_id}"
                )
            continue
        if not reachable or not isinstance(waypoints, list) or not waypoints:
            raise ValueError(
                f"navigation path reachability disagrees with finite cost: {region_id}"
            )
        try:
            cost_value = float(cost)
            route_length = float(path.get("route_length_m"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"navigation path cost and route length must be numeric: {region_id}"
            ) from exc
        if (
            not math.isfinite(cost_value)
            or not math.isfinite(route_length)
            or cost_value < 0.0
            or route_length < 0.0
            or abs(cost_value - route_length) > 1e-6
        ):
            raise ValueError(
                f"navigation path cost does not match route length: {region_id}"
            )


def validate_target_acceptance_claims(acceptance: dict) -> None:
    if acceptance.get("evidence_scope") != "target_vehicle":
        raise ValueError("target_vehicle dispatch requires target_vehicle acceptance")
    if acceptance.get("qualified_for_target_vehicle") is not True:
        raise ValueError("navigation acceptance is not qualified for the target vehicle")
    checks = acceptance.get("checks")
    if not isinstance(checks, dict):
        raise ValueError("navigation acceptance lacks target evidence checks")
    required_checks = (
        "navigation_report_identity_valid",
        "path_records_complete",
        "all_reachable_paths_pass_independent_geometry",
        "navigation_planner_qualified",
        "truth_source_qualified_and_independent",
        "truth_artifact_distinct_from_planning_inputs",
        "navigation_and_truth_timestamp_synchronized",
        "navigation_search_complete",
        "at_least_one_reachable_path_evaluated",
        "target_vehicle_evidence_passed",
    )
    failed = [name for name in required_checks if checks.get(name) is not True]
    if failed:
        raise ValueError(
            f"navigation acceptance target evidence checks did not pass: {failed}"
        )
    acceptance_config = acceptance.get("config")
    if not isinstance(acceptance_config, dict):
        raise ValueError("navigation acceptance lacks resource-limit configuration")
    resource_limits = (
        "maximum_path_records",
        "maximum_waypoints_per_path",
        "maximum_total_waypoints",
        "maximum_samples_per_path",
        "maximum_total_samples",
        "maximum_truth_window_cells",
    )
    invalid_limits = [
        name
        for name in resource_limits
        if (
            isinstance(acceptance_config.get(name), bool)
            or not isinstance(acceptance_config.get(name), int)
            or acceptance_config.get(name) < 1
        )
    ]
    if invalid_limits:
        raise ValueError(
            f"navigation acceptance has invalid resource limits: {invalid_limits}"
        )
    target_ceilings = GlobalNavigationAcceptanceConfig()
    excessive_limits = [
        name
        for name in resource_limits
        if acceptance_config[name] > getattr(target_ceilings, name)
    ]
    if excessive_limits:
        raise ValueError(
            f"navigation acceptance exceeds target resource ceilings: {excessive_limits}"
        )
    if (
        acceptance_config["maximum_total_waypoints"]
        < acceptance_config["maximum_waypoints_per_path"]
        or acceptance_config["maximum_total_samples"]
        < acceptance_config["maximum_samples_per_path"]
    ):
        raise ValueError("navigation acceptance has inconsistent resource limits")


def build_selected_route_handoff(
    dispatch: dict,
    navigation: dict | None,
    acceptance: dict | None,
    *,
    evidence_scope: str,
) -> dict | None:
    selected = dispatch.get("selected_region")
    if navigation is None or selected is None:
        return None
    region_id = selected["region_id"]
    path = navigation["paths"][region_id]
    if path.get("status") not in {"reachable", "reachable_search_truncated"}:
        raise ValueError("selected region does not have a reachable navigation path")
    accepted_path = None if acceptance is None else acceptance["paths"].get(region_id)
    provenance = dispatch.get("navigation_provenance", {})
    target_qualified = bool(
        evidence_scope == "target_vehicle"
        and acceptance is not None
        and acceptance.get("qualified_for_target_vehicle") is True
        and isinstance(accepted_path, dict)
        and accepted_path.get("evaluated") is True
        and accepted_path.get("passed") is True
    )
    handoff = {
        "schema": "sanitation-global-route-handoff/1",
        "evidence_scope": evidence_scope,
        "atlas_lineage_id": navigation["atlas_lineage_id"],
        "atlas_revision": navigation["atlas_revision"],
        "atlas_timestamp_s": navigation.get("atlas_timestamp_s"),
        "atlas_manifest_sha256": dispatch.get("atlas", {}).get("manifest_sha256"),
        "region_id": region_id,
        "start_xy_m": navigation["start_xy_m"],
        "navigation_report_id": navigation["report_id"],
        "navigation_report_sha256": provenance.get("report_sha256"),
        "path": path,
        "independent_acceptance": accepted_path,
        "acceptance_id": None if acceptance is None else acceptance["acceptance_id"],
        "acceptance_report_sha256": provenance.get("acceptance_report_sha256"),
        "safety_envelope_sha256": provenance.get("safety_envelope_sha256"),
        "required_static_clearance_m": provenance.get(
            "required_static_clearance_m"
        ),
        "required_dynamic_clearance_m": provenance.get(
            "required_dynamic_clearance_m"
        ),
        "qualified_for_target_vehicle": target_qualified,
        "motion_authorized": False,
        "next_required_stage": (
            "nav2_path_follower_with_live_obstacle_monitor_then_local_safety_plan"
        ),
    }
    handoff["route_handoff_id"] = computed_route_handoff_id(handoff)
    return handoff


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select the next confirmed-litter service window from a tiled atlas"
    )
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--pose-x", type=float, required=True)
    parser.add_argument("--pose-y", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-output")
    parser.add_argument("--route-output")
    parser.add_argument("--navigation-costs")
    parser.add_argument("--navigation-acceptance")
    parser.add_argument("--safety-envelope")
    parser.add_argument("--allow-euclidean-development", action="store_true")
    parser.add_argument(
        "--evidence-scope", choices=("development", "target_vehicle"), default="development"
    )
    parser.add_argument("--litter-threshold", type=float, default=0.40)
    parser.add_argument("--minimum-litter-observations", type=int, default=2)
    parser.add_argument("--local-window-size", type=float, default=40.0)
    parser.add_argument("--cruise-speed", type=float, default=1.20)
    parser.add_argument("--drive-energy-wh-per-m", type=float, default=0.75)
    parser.add_argument("--time-priority", type=float, default=0.02)
    parser.add_argument("--target-reward-weight", type=float, default=0.40)
    args = parser.parse_args()

    atlas_path = Path(args.atlas).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite dispatch report: {output}")
    atlas = TiledSemanticMap.load(atlas_path)
    costs = None
    provenance = None
    cost_path = None
    payload = None
    acceptance = None
    if args.navigation_costs:
        cost_path = Path(args.navigation_costs).resolve()
        payload = json.loads(cost_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "sanitation-global-navigation-costs/1":
            raise ValueError("navigation-cost report has an unsupported schema")
        AtlasGridNavigationPlanner.verify_report_id(payload)
        if payload.get("atlas_lineage_id") != atlas.lineage_id:
            raise ValueError("navigation-cost report atlas lineage does not match")
        if int(payload.get("atlas_revision", -1)) != atlas.revision:
            raise ValueError("navigation-cost report atlas revision does not match")
        bound_start = payload.get("start_xy_m")
        if not isinstance(bound_start, list) or len(bound_start) != 2:
            raise ValueError("navigation-cost report requires start_xy_m with two coordinates")
        try:
            parsed_start = (float(bound_start[0]), float(bound_start[1]))
        except (TypeError, ValueError) as exc:
            raise ValueError("navigation-cost report start_xy_m must be numeric") from exc
        requested_start = (float(args.pose_x), float(args.pose_y))
        if not all(math.isfinite(value) for value in parsed_start):
            raise ValueError("navigation-cost report start_xy_m must be finite")
        if any(
            abs(actual - expected) > 1e-6
            for actual, expected in zip(parsed_start, requested_start)
        ):
            raise ValueError("navigation-cost report start_xy_m does not match requested pose")
        raw_costs = payload.get("costs_m")
        if not isinstance(raw_costs, dict):
            raise ValueError("navigation-cost report requires a costs_m object")
        raw_paths = payload.get("paths")
        if not isinstance(raw_paths, dict) or set(raw_paths) != set(raw_costs):
            raise ValueError(
                "navigation-cost report costs_m and paths region ids differ"
            )
        raw_provenance = payload.get("provenance", {})
        if not isinstance(raw_provenance, dict):
            raise ValueError("navigation-cost report provenance must be an object")
        costs = raw_costs
        provenance = {
            **raw_provenance,
            "atlas_lineage_id": payload["atlas_lineage_id"],
            "atlas_revision": payload["atlas_revision"],
            "start_xy_m": list(parsed_start),
            "identity_schema": payload["identity_schema"],
            "report_id": payload["report_id"],
            "report_path": str(cost_path),
            "report_sha256": sha256(cost_path),
        }
    if args.navigation_acceptance:
        if cost_path is None or payload is None or provenance is None:
            raise ValueError("--navigation-acceptance requires --navigation-costs")
        acceptance_path = Path(args.navigation_acceptance).resolve()
        acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
        GlobalNavigationAcceptance.verify_acceptance_id(acceptance)
        if acceptance.get("schema") != "sanitation-global-navigation-acceptance/1":
            raise ValueError("navigation acceptance has an unsupported schema")
        accepted_navigation = acceptance.get("navigation", {})
        if acceptance.get("passed") is not True:
            raise ValueError("navigation acceptance did not pass")
        if args.evidence_scope == "target_vehicle":
            validate_target_acceptance_claims(acceptance)
        if accepted_navigation.get("report_sha256") != sha256(cost_path):
            raise ValueError("navigation acceptance is not bound to this navigation report")
        if accepted_navigation.get("report_id") != payload.get("report_id"):
            raise ValueError("navigation acceptance report_id does not match navigation costs")
        if accepted_navigation.get("atlas_lineage_id") != atlas.lineage_id:
            raise ValueError("navigation acceptance atlas lineage does not match")
        if int(accepted_navigation.get("atlas_revision", -1)) != atlas.revision:
            raise ValueError("navigation acceptance atlas revision does not match")
        if set(acceptance.get("paths", {})) != set(payload.get("paths", {})):
            raise ValueError("navigation acceptance paths do not cover the navigation report")
        accepted_paths = acceptance.get("paths", {})
        if any(
            value is not None
            and not (
                accepted_paths.get(region_id, {}).get("evaluated") is True
                and accepted_paths.get(region_id, {}).get("passed") is True
            )
            for region_id, value in raw_costs.items()
        ):
            raise ValueError("navigation acceptance did not pass every reachable path")
        provenance.update({
            "paths_safety_validated": True,
            "acceptance_identity_schema": acceptance["identity_schema"],
            "acceptance_id": acceptance["acceptance_id"],
            "acceptance_report_path": str(acceptance_path),
            "acceptance_report_sha256": sha256(acceptance_path),
            "acceptance_qualified_for_target_vehicle": (
                acceptance.get("qualified_for_target_vehicle") is True
            ),
            "acceptance_truth_manifest_sha256": acceptance.get("truth", {}).get(
                "manifest_sha256"
            ),
        })
    if args.evidence_scope == "target_vehicle" and args.allow_euclidean_development:
        raise ValueError("--allow-euclidean-development cannot be used for target_vehicle evidence")
    if args.evidence_scope == "target_vehicle" and costs is None:
        raise ValueError("target_vehicle dispatch requires --navigation-costs")
    if args.evidence_scope == "target_vehicle" and not args.navigation_acceptance:
        raise ValueError("target_vehicle dispatch requires --navigation-acceptance")
    if args.evidence_scope == "target_vehicle" and not args.safety_envelope:
        raise ValueError("target_vehicle dispatch requires --safety-envelope")
    if args.safety_envelope:
        envelope_path = Path(args.safety_envelope).resolve()
        envelope = SpatialSafetyEnvelope.load(envelope_path)
        if args.evidence_scope == "target_vehicle" and not envelope.qualified_for_target_vehicle:
            raise ValueError("spatial safety envelope is not qualified for the target vehicle")
        if provenance is not None:
            if args.navigation_acceptance:
                acceptance_config = acceptance.get("config", {})
                if (
                    float(acceptance_config.get("required_static_clearance_m", -1.0))
                    + 1e-9 < envelope.static_required_clearance_m
                    or float(acceptance_config.get("required_dynamic_clearance_m", -1.0))
                    + 1e-9 < envelope.dynamic_required_clearance_m
                ):
                    raise ValueError(
                        "navigation acceptance clearances are smaller than the current safety envelope"
                    )
            provenance.update({
                "safety_envelope_path": str(envelope_path),
                "safety_envelope_sha256": sha256(envelope_path),
                "required_static_clearance_m": envelope.static_required_clearance_m,
                "required_dynamic_clearance_m": envelope.dynamic_required_clearance_m,
            })
    scheduler = GlobalServiceScheduler(atlas, GlobalServiceSchedulerConfig(
        litter_threshold=args.litter_threshold,
        minimum_litter_observations=args.minimum_litter_observations,
        local_window_size_m=args.local_window_size,
        cruise_speed_mps=args.cruise_speed,
        drive_energy_wh_per_m=args.drive_energy_wh_per_m,
        time_priority_wh_per_s=args.time_priority,
        target_reward_weight=args.target_reward_weight,
        provenance={"source": "command_line"},
    ))
    if payload is not None:
        validate_navigation_region_bindings(payload, scheduler)
    report = scheduler.dispatch(
        (args.pose_x, args.pose_y),
        navigation_costs_m=costs,
        navigation_provenance=provenance,
        allow_euclidean_development=args.allow_euclidean_development,
        evidence_scope=args.evidence_scope,
    )
    report["atlas"]["manifest_path"] = str(atlas_path / "manifest.json")
    report["atlas"]["manifest_sha256"] = sha256(atlas_path / "manifest.json")
    report["selected_navigation_path"] = build_selected_route_handoff(
        report,
        payload,
        acceptance,
        evidence_scope=args.evidence_scope,
    )

    if args.route_output and report["selected_navigation_path"] is not None:
        route_output = Path(args.route_output).resolve()
        if route_output.exists():
            raise FileExistsError(f"refusing to overwrite route handoff: {route_output}")
        route_output.parent.mkdir(parents=True, exist_ok=True)
        route_output.write_text(
            json.dumps(
                report["selected_navigation_path"], ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        report["selected_navigation_path_artifact"] = {
            "path": str(route_output),
            "sha256": sha256(route_output),
        }
    else:
        report["selected_navigation_path_artifact"] = None

    if args.window_output and report["selected_region"] is not None:
        window_output = Path(args.window_output).resolve()
        if window_output.exists() and any(window_output.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty window output: {window_output}")
        window_output.mkdir(parents=True, exist_ok=True)
        center = tuple(report["selected_region"]["centroid_xy_m"])
        window = atlas.extract_window(
            center,
            width_m=args.local_window_size,
            height_m=args.local_window_size,
        )
        grid_path = window_output / "grid.npz"
        mask_path = window_output / "observed_mask.npy"
        image_path = window_output / "occupancy.png"
        window.grid.save(str(grid_path))
        np.save(mask_path, window.observed_mask, allow_pickle=False)
        window.grid.render(str(image_path))
        report["selected_service_window"]["artifacts"] = {
            "grid": {"path": str(grid_path), "sha256": sha256(grid_path)},
            "observed_mask": {"path": str(mask_path), "sha256": sha256(mask_path)},
            "occupancy": {"path": str(image_path), "sha256": sha256(image_path)},
        }
    report["decision_id"] = GlobalServiceScheduler.computed_decision_id(report)
    GlobalServiceScheduler.verify_decision_id(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
