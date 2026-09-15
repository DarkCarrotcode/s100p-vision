from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

from sanitation_vision.global_navigation import (
    AtlasGridNavigationConfig,
    AtlasGridNavigationPlanner,
)
from sanitation_vision.global_navigation_evaluation import (
    GlobalNavigationAcceptance,
    GlobalNavigationAcceptanceConfig,
    evaluate_global_navigation,
)
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.safety import SpatialSafetyEnvelope
from sanitation_vision.tiled_mapping import TiledSemanticMap
from tools.dispatch_global_litter import (
    computed_route_handoff_id,
    main as dispatch_main,
)


def make_atlas(*, obstacle: bool = False, unknown: bool = False) -> TiledSemanticMap:
    base = GridConfig(
        width_m=5.0,
        height_m=5.0,
        resolution_m=1.0,
        origin_x_m=0.0,
        origin_y_m=0.0,
        litter_confirmation_hits=2,
    )
    source = SemanticOccupancyGrid(replace(base, width_m=10.0, height_m=6.0))
    source.observed_mask[:] = True
    target = source.world_to_cell(8.5, 2.5)
    assert target is not None
    source.litter_score[target] = 2.0
    source.litter_hits[target] = 2
    source.litter_revision[target] = 1
    if obstacle:
        blocked = source.world_to_cell(5.5, 2.5)
        assert blocked is not None
        source.static_log_odds[blocked] = 4.0
        source.static_hits[blocked] = 2
    if unknown:
        stripe_col = source.world_to_cell(5.5, 2.5)[1]
        source.observed_mask[:, stripe_col] = False
    source.revision = 1
    source.coverage_revision = 1
    atlas = TiledSemanticMap(tile_size_m=5.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id=f"truth-{obstacle}-{unknown}")
    atlas.advance_time(1.0)
    return atlas


def navigation_report(atlas: TiledSemanticMap) -> dict:
    planner = AtlasGridNavigationPlanner(atlas, AtlasGridNavigationConfig(
        static_clearance_m=0.0,
        dynamic_clearance_m=0.0,
        near_obstacle_margin_m=0.0,
        near_obstacle_cost_per_m=0.0,
        goal_tolerance_m=0.0,
        bounds_margin_m=1.0,
    ))
    return planner.plan_costs((1.5, 2.5), atlas.confirmed_litter_regions())


def config(*, scope: str = "development", truth: dict | None = None) -> GlobalNavigationAcceptanceConfig:
    return GlobalNavigationAcceptanceConfig(
        required_static_clearance_m=0.1,
        required_dynamic_clearance_m=0.1,
        start_tolerance_m=0.1,
        endpoint_tolerance_m=0.1,
        length_tolerance_m=0.01,
        evidence_scope=scope,
        navigation_report_sha256="c" * 64,
        truth_manifest_sha256="b" * 64,
        truth_provenance=truth or {},
    )


def test_development_acceptance_passes_geometry_but_never_qualifies_vehicle() -> None:
    atlas = make_atlas()
    report = evaluate_global_navigation(navigation_report(atlas), atlas, config())
    assert report["passed"] is True
    assert report["qualified_for_target_vehicle"] is False
    assert report["checks"]["all_reachable_paths_pass_independent_geometry"] is True
    assert report["aggregate"]["reachable_path_count"] == 1
    assert report["aggregate"]["sample_count"] > 1
    GlobalNavigationAcceptance.verify_acceptance_id(report)


def test_independent_truth_obstacle_rejects_planner_input_path() -> None:
    planning = make_atlas()
    truth = make_atlas(obstacle=True)
    report = evaluate_global_navigation(navigation_report(planning), truth, config())
    assert report["passed"] is False
    path = next(iter(report["paths"].values()))
    assert path["static_clearance_violations"] > 0
    assert path["checks"]["static_clearance_satisfied"] is False


def test_unobserved_truth_strip_rejects_path() -> None:
    planning = make_atlas()
    truth = make_atlas(unknown=True)
    report = evaluate_global_navigation(navigation_report(planning), truth, config())
    assert report["passed"] is False
    path = next(iter(report["paths"].values()))
    assert path["unobserved_truth_count"] > 0
    assert path["checks"]["truth_fully_observed"] is False


def test_length_tamper_recomputed_identity_is_still_rejected_geometrically() -> None:
    atlas = make_atlas()
    navigation = navigation_report(atlas)
    region_id = next(iter(navigation["paths"]))
    navigation["paths"][region_id]["route_length_m"] += 1.0
    navigation["costs_m"][region_id] += 1.0
    navigation["report_id"] = AtlasGridNavigationPlanner.computed_report_id(navigation)
    report = evaluate_global_navigation(navigation, atlas, config())
    assert report["passed"] is False
    assert report["paths"][region_id]["checks"]["route_length_consistent"] is False


def test_target_vehicle_requires_independent_qualified_synchronized_truth() -> None:
    planning = make_atlas()
    truth = make_atlas()
    navigation = navigation_report(planning)
    navigation["provenance"] = {
        **navigation["provenance"],
        "qualified": True,
        "evidence_scope": "target_vehicle",
        "planner": "nav2-smac-target-vehicle",
        "atlas_manifest_sha256": "a" * 64,
    }
    navigation["report_id"] = AtlasGridNavigationPlanner.computed_report_id(navigation)
    truth_provenance = {
        "schema": "sanitation-global-navigation-truth/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "independent_of_planning_map": True,
        "coordinate_frame": "map",
        "source": "independent-survey-and-lidar-map",
        "artifact_sha256": "b" * 64,
        "report_sha256": "d" * 64,
    }
    accepted = evaluate_global_navigation(
        navigation, truth, config(scope="target_vehicle", truth=truth_provenance)
    )
    assert accepted["passed"] is True
    assert accepted["qualified_for_target_vehicle"] is True

    same_artifact = evaluate_global_navigation(
        navigation,
        truth,
        GlobalNavigationAcceptanceConfig(
            **{
                **config(scope="target_vehicle", truth=truth_provenance).__dict__,
                "truth_manifest_sha256": "a" * 64,
                "truth_provenance": {
                    **truth_provenance,
                    "artifact_sha256": "a" * 64,
                },
            }
        ),
    )
    assert same_artifact["passed"] is False
    assert same_artifact["checks"]["truth_artifact_distinct_from_planning_inputs"] is False


def test_target_vehicle_rejects_same_lineage_and_stale_truth() -> None:
    planning = make_atlas()
    navigation = navigation_report(planning)
    navigation["provenance"] = {
        **navigation["provenance"],
        "qualified": True,
        "evidence_scope": "target_vehicle",
        "planner": "nav2",
        "atlas_manifest_sha256": "a" * 64,
    }
    navigation["report_id"] = AtlasGridNavigationPlanner.computed_report_id(navigation)
    truth_provenance = {
        "schema": "sanitation-global-navigation-truth/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "independent_of_planning_map": True,
        "coordinate_frame": "map",
        "source": "independent-survey",
        "artifact_sha256": "b" * 64,
        "report_sha256": "d" * 64,
    }
    same_lineage = evaluate_global_navigation(
        navigation,
        planning,
        config(scope="target_vehicle", truth=truth_provenance),
    )
    assert same_lineage["passed"] is False
    assert same_lineage["checks"]["truth_artifact_distinct_from_planning_inputs"] is False

    stale_truth = make_atlas()
    stale_truth.advance_time(2.0)
    stale = evaluate_global_navigation(
        navigation,
        stale_truth,
        config(scope="target_vehicle", truth=truth_provenance),
    )
    assert stale["passed"] is False
    assert stale["checks"]["navigation_and_truth_timestamp_synchronized"] is False


def test_target_vehicle_acceptance_needs_an_evaluated_reachable_path() -> None:
    planning = make_atlas()
    truth = make_atlas()
    navigation = navigation_report(planning)
    navigation["provenance"] = {
        **navigation["provenance"],
        "qualified": True,
        "evidence_scope": "target_vehicle",
        "planner": "nav2",
        "atlas_manifest_sha256": "a" * 64,
    }
    region_id = next(iter(navigation["paths"]))
    navigation["costs_m"][region_id] = None
    navigation["paths"][region_id] = {
        "status": "unreachable",
        "region_centroid_xy_m": navigation["paths"][region_id]["region_centroid_xy_m"],
        "goal_candidate_count": 1,
        "route_length_m": None,
        "endpoint_xy_m": None,
        "waypoints_xy_m": [],
    }
    navigation["report_id"] = AtlasGridNavigationPlanner.computed_report_id(navigation)
    truth_provenance = {
        "schema": "sanitation-global-navigation-truth/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "independent_of_planning_map": True,
        "coordinate_frame": "map",
        "source": "independent-survey",
        "artifact_sha256": "b" * 64,
        "report_sha256": "d" * 64,
    }
    report = evaluate_global_navigation(
        navigation, truth, config(scope="target_vehicle", truth=truth_provenance)
    )
    assert report["passed"] is False
    assert report["checks"]["at_least_one_reachable_path_evaluated"] is False


def test_acceptance_identity_detects_tampering() -> None:
    atlas = make_atlas()
    report = evaluate_global_navigation(navigation_report(atlas), atlas, config())
    report["passed"] = False
    with pytest.raises(ValueError, match="does not match"):
        GlobalNavigationAcceptance.verify_acceptance_id(report)


def test_acceptance_rejects_paths_that_exceed_compute_budgets() -> None:
    atlas = make_atlas()
    navigation = navigation_report(atlas)
    region_id = next(iter(navigation["paths"]))

    too_many_waypoints = copy.deepcopy(navigation)
    first = too_many_waypoints["paths"][region_id]["waypoints_xy_m"][0]
    too_many_waypoints["paths"][region_id]["waypoints_xy_m"] = [first] * 3
    too_many_waypoints["report_id"] = AtlasGridNavigationPlanner.computed_report_id(
        too_many_waypoints
    )
    with pytest.raises(ValueError, match="maximum_waypoints_per_path"):
        evaluate_global_navigation(
            too_many_waypoints,
            atlas,
            replace(config(), maximum_waypoints_per_path=2),
        )

    with pytest.raises(ValueError, match="maximum_samples_per_path"):
        evaluate_global_navigation(
            navigation,
            atlas,
            replace(
                config(),
                maximum_samples_per_path=3,
                maximum_total_samples=3,
            ),
        )

    with pytest.raises(ValueError, match="maximum_truth_window_cells"):
        evaluate_global_navigation(
            navigation,
            atlas,
            replace(config(), maximum_truth_window_cells=10),
        )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_target_dispatch_requires_and_consumes_independent_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planning = make_atlas()
    truth = make_atlas()
    planning_path = tmp_path / "planning_atlas"
    truth_path = tmp_path / "truth_atlas"
    planning.save(planning_path)
    truth.save(truth_path)

    navigation = navigation_report(planning)
    navigation["provenance"] = {
        **navigation["provenance"],
        "qualified": True,
        "evidence_scope": "target_vehicle",
        "planner": "nav2-smac-target-vehicle",
        "atlas_manifest_sha256": file_sha256(planning_path / "manifest.json"),
    }
    navigation["report_id"] = AtlasGridNavigationPlanner.computed_report_id(navigation)
    navigation_path = tmp_path / "navigation.json"
    navigation_path.write_text(json.dumps(navigation), encoding="utf-8")

    truth_manifest_sha = file_sha256(truth_path / "manifest.json")
    acceptance = evaluate_global_navigation(
        navigation,
        truth,
        GlobalNavigationAcceptanceConfig(
            required_static_clearance_m=0.1,
            required_dynamic_clearance_m=0.1,
            start_tolerance_m=0.1,
            endpoint_tolerance_m=0.1,
            length_tolerance_m=0.01,
            evidence_scope="target_vehicle",
            navigation_report_sha256=file_sha256(navigation_path),
            truth_manifest_sha256=truth_manifest_sha,
            truth_provenance={
                "schema": "sanitation-global-navigation-truth/1",
                "evidence_scope": "target_vehicle",
                "qualified": True,
                "independent_of_planning_map": True,
                "coordinate_frame": "map",
                "source": "independent-survey-and-lidar-map",
                "artifact_sha256": truth_manifest_sha,
                "report_sha256": "d" * 64,
            },
        ),
    )
    assert acceptance["qualified_for_target_vehicle"] is True
    acceptance_path = tmp_path / "acceptance.json"
    acceptance_path.write_text(json.dumps(acceptance), encoding="utf-8")
    envelope_path = tmp_path / "safety_envelope.json"
    envelope_path.write_text(json.dumps(SpatialSafetyEnvelope(
        vehicle_radius_m=0.05,
        safety_margin_m=0.05,
        dynamic_motion_allowance_m=0.0,
        provenance={"qualified_for_target_vehicle": True},
    ).to_dict()), encoding="utf-8")

    output = tmp_path / "dispatch.json"
    route_output = tmp_path / "selected_route.json"
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(acceptance_path),
        "--safety-envelope", str(envelope_path),
        "--evidence-scope", "target_vehicle",
        "--route-output", str(route_output),
        "--output", str(output),
    ])
    dispatch_main()
    dispatch = json.loads(output.read_text(encoding="utf-8"))
    assert dispatch["motion_authorized"] is False
    assert dispatch["navigation_provenance"]["acceptance_id"] == acceptance["acceptance_id"]
    assert dispatch["navigation_provenance"]["paths_safety_validated"] is True
    assert dispatch["navigation_provenance"]["acceptance_qualified_for_target_vehicle"] is True
    route = json.loads(route_output.read_text(encoding="utf-8"))
    selected_region_id = dispatch["selected_region"]["region_id"]
    assert route["schema"] == "sanitation-global-route-handoff/1"
    assert route["region_id"] == selected_region_id
    assert route["path"] == navigation["paths"][selected_region_id]
    assert route["acceptance_id"] == acceptance["acceptance_id"]
    assert route["atlas_manifest_sha256"] == file_sha256(
        planning_path / "manifest.json"
    )
    assert route["navigation_report_sha256"] == file_sha256(navigation_path)
    assert route["acceptance_report_sha256"] == file_sha256(acceptance_path)
    assert route["safety_envelope_sha256"] == file_sha256(envelope_path)
    assert route["qualified_for_target_vehicle"] is True
    assert route["motion_authorized"] is False
    assert route["route_handoff_id"] == computed_route_handoff_id(route)
    assert dispatch["selected_navigation_path"] == route
    assert dispatch["selected_navigation_path_artifact"]["sha256"] == file_sha256(
        route_output
    )

    contradictory_acceptance = copy.deepcopy(acceptance)
    contradictory_acceptance["checks"]["target_vehicle_evidence_passed"] = False
    contradictory_acceptance["acceptance_id"] = (
        GlobalNavigationAcceptance.computed_acceptance_id(contradictory_acceptance)
    )
    contradictory_path = tmp_path / "contradictory_acceptance.json"
    contradictory_path.write_text(json.dumps(contradictory_acceptance), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(contradictory_path),
        "--safety-envelope", str(envelope_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "contradictory_dispatch.json"),
    ])
    with pytest.raises(ValueError, match="target evidence checks"):
        dispatch_main()

    unbounded_acceptance = copy.deepcopy(acceptance)
    unbounded_acceptance["config"].pop("maximum_total_samples")
    unbounded_acceptance["acceptance_id"] = (
        GlobalNavigationAcceptance.computed_acceptance_id(unbounded_acceptance)
    )
    unbounded_path = tmp_path / "unbounded_acceptance.json"
    unbounded_path.write_text(json.dumps(unbounded_acceptance), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(unbounded_path),
        "--safety-envelope", str(envelope_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "unbounded_dispatch.json"),
    ])
    with pytest.raises(ValueError, match="invalid resource limits"):
        dispatch_main()

    excessive_acceptance = copy.deepcopy(acceptance)
    excessive_acceptance["config"]["maximum_total_samples"] = 250_001
    excessive_acceptance["acceptance_id"] = (
        GlobalNavigationAcceptance.computed_acceptance_id(excessive_acceptance)
    )
    excessive_path = tmp_path / "excessive_acceptance.json"
    excessive_path.write_text(json.dumps(excessive_acceptance), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(excessive_path),
        "--safety-envelope", str(envelope_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "excessive_dispatch.json"),
    ])
    with pytest.raises(ValueError, match="target resource ceilings"):
        dispatch_main()

    wrong_centroid_navigation = copy.deepcopy(navigation)
    path_record = wrong_centroid_navigation["paths"][next(iter(navigation["paths"]))]
    path_record["region_centroid_xy_m"][0] += 0.25
    endpoint = tuple(path_record["endpoint_xy_m"])
    centroid = tuple(path_record["region_centroid_xy_m"])
    endpoint_offset = math.dist(endpoint, centroid)
    path_record["endpoint_to_centroid_m"] = endpoint_offset
    waypoints = [tuple(point) for point in path_record["waypoints_xy_m"]]
    geometric_length = sum(
        math.dist(left, right) for left, right in zip(waypoints, waypoints[1:])
    )
    path_record["route_length_m"] = geometric_length + endpoint_offset
    region_id = next(iter(wrong_centroid_navigation["costs_m"]))
    wrong_centroid_navigation["costs_m"][region_id] = path_record["route_length_m"]
    wrong_centroid_navigation["report_id"] = (
        AtlasGridNavigationPlanner.computed_report_id(wrong_centroid_navigation)
    )
    wrong_centroid_path = tmp_path / "wrong_centroid_navigation.json"
    wrong_centroid_path.write_text(
        json.dumps(wrong_centroid_navigation), encoding="utf-8"
    )
    wrong_centroid_acceptance = evaluate_global_navigation(
        wrong_centroid_navigation,
        truth,
        GlobalNavigationAcceptanceConfig(
            required_static_clearance_m=0.1,
            required_dynamic_clearance_m=0.1,
            start_tolerance_m=0.1,
            endpoint_tolerance_m=0.1,
            length_tolerance_m=0.01,
            evidence_scope="target_vehicle",
            navigation_report_sha256=file_sha256(wrong_centroid_path),
            truth_manifest_sha256=truth_manifest_sha,
            truth_provenance={
                "schema": "sanitation-global-navigation-truth/1",
                "evidence_scope": "target_vehicle",
                "qualified": True,
                "independent_of_planning_map": True,
                "coordinate_frame": "map",
                "source": "independent-survey-and-lidar-map",
                "artifact_sha256": truth_manifest_sha,
                "report_sha256": "d" * 64,
            },
        ),
    )
    assert wrong_centroid_acceptance["qualified_for_target_vehicle"] is True
    wrong_centroid_acceptance_path = tmp_path / "wrong_centroid_acceptance.json"
    wrong_centroid_acceptance_path.write_text(
        json.dumps(wrong_centroid_acceptance), encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(wrong_centroid_path),
        "--navigation-acceptance", str(wrong_centroid_acceptance_path),
        "--safety-envelope", str(envelope_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "wrong_centroid_dispatch.json"),
    ])
    with pytest.raises(ValueError, match="centroid does not match current atlas"):
        dispatch_main()

    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(acceptance_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "missing_envelope.json"),
    ])
    with pytest.raises(ValueError, match="--safety-envelope"):
        dispatch_main()

    larger_envelope_path = tmp_path / "larger_safety_envelope.json"
    larger_envelope_path.write_text(json.dumps(SpatialSafetyEnvelope(
        vehicle_radius_m=0.10,
        safety_margin_m=0.10,
        dynamic_motion_allowance_m=0.10,
        provenance={"qualified_for_target_vehicle": True},
    ).to_dict()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--navigation-acceptance", str(acceptance_path),
        "--safety-envelope", str(larger_envelope_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "undersized_acceptance.json"),
    ])
    with pytest.raises(ValueError, match="smaller than the current safety envelope"):
        dispatch_main()

    monkeypatch.setattr(sys, "argv", [
        "dispatch_global_litter.py",
        "--atlas", str(planning_path),
        "--pose-x", "1.5",
        "--pose-y", "2.5",
        "--navigation-costs", str(navigation_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "must_not_exist.json"),
    ])
    with pytest.raises(ValueError, match="--navigation-acceptance"):
        dispatch_main()
