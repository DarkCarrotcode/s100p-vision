from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from sanitation_vision.global_planning import (
    GlobalServiceScheduler,
    GlobalServiceSchedulerConfig,
)
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.tiled_mapping import TiledSemanticMap


def atlas_with_regions() -> TiledSemanticMap:
    base = GridConfig(
        width_m=10.0,
        height_m=10.0,
        resolution_m=1.0,
        origin_x_m=0.0,
        origin_y_m=0.0,
        litter_confirmation_hits=2,
    )
    source = SemanticOccupancyGrid(replace(base, width_m=30.0, height_m=4.0))
    for x_m, score in ((2.5, 0.8), (20.5, 4.0)):
        cell = source.world_to_cell(x_m, 1.5)
        assert cell is not None
        source.litter_score[cell] = score
        source.litter_hits[cell] = 2
        source.litter_revision[cell] = 1
        source.observed_mask[cell] = True
    source.revision = 1
    source.coverage_revision = 1
    atlas = TiledSemanticMap(tile_size_m=10.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="two-regions")
    return atlas


def test_confirmed_regions_merge_across_tile_boundary_and_exclude_candidates() -> None:
    base = GridConfig(
        width_m=2.0, height_m=2.0, resolution_m=1.0,
        origin_x_m=0.0, origin_y_m=0.0,
        litter_confirmation_hits=2,
    )
    source = SemanticOccupancyGrid(replace(base, width_m=6.0))
    for x_m in (1.5, 2.5):
        cell = source.world_to_cell(x_m, 0.5)
        assert cell is not None
        source.litter_score[cell] = 0.9
        source.litter_hits[cell] = 2
        source.litter_revision[cell] = 1
        source.observed_mask[cell] = True
    unconfirmed = source.world_to_cell(4.5, 0.5)
    candidate = source.world_to_cell(5.5, 0.5)
    assert unconfirmed is not None and candidate is not None
    source.litter_score[unconfirmed] = 1.0
    source.litter_hits[unconfirmed] = 1
    source.candidate_litter_score[candidate] = 5.0
    source.candidate_litter_hits[candidate] = 5
    source.observed_mask[unconfirmed] = True
    source.observed_mask[candidate] = True
    source.revision = 1
    source.coverage_revision = 1
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="cross-boundary")

    regions = atlas.confirmed_litter_regions(
        litter_threshold=0.4, minimum_litter_observations=2
    )
    assert len(regions) == 1
    assert regions[0].cell_count == 2
    assert regions[0].area_m2 == 2.0
    assert regions[0].bounds_xy_m == (1.0, 0.0, 3.0, 1.0)
    assert regions[0].centroid_xy_m == pytest.approx((2.0, 0.5))
    assert regions[0].total_score == pytest.approx(1.8)


def test_development_dispatch_is_energy_aware_and_never_authorizes_motion() -> None:
    atlas = atlas_with_regions()
    scheduler = GlobalServiceScheduler(atlas, GlobalServiceSchedulerConfig(
        local_window_size_m=10.0,
        drive_energy_wh_per_m=1.0,
        target_reward_weight=0.1,
    ))
    report = scheduler.dispatch(
        (0.5, 1.5), allow_euclidean_development=True
    )
    assert report["summary"]["confirmed_region_count"] == 2
    assert report["selected_region"]["centroid_xy_m"] == pytest.approx([2.5, 1.5])
    assert report["cost_source"] == "euclidean_lower_bound_development_only"
    assert report["motion_authorized"] is False
    assert report["next_required_stage"] == (
        "navigate_to_service_window_then_run_local_safety_planner"
    )
    assert report["decision_id"] == scheduler.dispatch(
        (0.5, 1.5), allow_euclidean_development=True
    )["decision_id"]
    scheduler.verify_decision_id(report)
    report["selected_region"]["total_score"] += 1.0
    with pytest.raises(ValueError, match="does not match"):
        scheduler.verify_decision_id(report)


def test_external_navigation_cost_can_mark_near_region_unavailable() -> None:
    atlas = atlas_with_regions()
    scheduler = GlobalServiceScheduler(atlas)
    regions = scheduler.regions()
    near = min(regions, key=lambda region: region.centroid_xy_m[0])
    far = max(regions, key=lambda region: region.centroid_xy_m[0])
    report = scheduler.dispatch(
        (0.5, 1.5),
        navigation_costs_m={near.region_id: None, far.region_id: 25.0},
        navigation_provenance={"source": "nav2-development"},
    )
    assert report["selected_region"]["region_id"] == far.region_id
    assert report["summary"]["reachable_region_count"] == 1
    assert report["summary"]["unavailable_region_count"] == 1


def test_target_vehicle_requires_bound_safety_validated_navigation_costs() -> None:
    atlas = atlas_with_regions()
    scheduler = GlobalServiceScheduler(atlas)
    regions = scheduler.regions()
    costs = {
        region.region_id: max(1.0, region.centroid_xy_m[0])
        for region in regions
    }
    with pytest.raises(ValueError, match="navigation costs"):
        scheduler.dispatch((0.0, 0.0), evidence_scope="target_vehicle")
    with pytest.raises(ValueError, match="qualified"):
        scheduler.dispatch(
            (0.0, 0.0),
            navigation_costs_m=costs,
            navigation_provenance={"qualified": False},
            evidence_scope="target_vehicle",
        )
    report = scheduler.dispatch(
        (0.0, 0.0),
        navigation_costs_m=costs,
        navigation_provenance={
            "qualified": True,
            "evidence_scope": "target_vehicle",
            "paths_safety_validated": True,
            "atlas_lineage_id": atlas.lineage_id,
            "atlas_revision": atlas.revision,
            "start_xy_m": [0.0, 0.0],
            "report_sha256": "a" * 64,
            "planner": "nav2-smac-target-vehicle-validation",
            "identity_schema": "sanitation-global-navigation-costs-identity/1",
            "report_id": "b" * 16,
            "acceptance_identity_schema": "sanitation-global-navigation-acceptance-identity/1",
            "acceptance_id": "c" * 16,
            "acceptance_report_sha256": "d" * 64,
            "acceptance_qualified_for_target_vehicle": True,
            "safety_envelope_sha256": "e" * 64,
            "required_static_clearance_m": 0.6,
            "required_dynamic_clearance_m": 1.0,
        },
        evidence_scope="target_vehicle",
    )
    assert report["summary"]["selected_region_id"] is not None
    assert report["motion_authorized"] is False


def test_navigation_provenance_must_match_dispatch_start_and_target_hash() -> None:
    atlas = atlas_with_regions()
    scheduler = GlobalServiceScheduler(atlas)
    costs = {
        region.region_id: math.dist((0.0, 0.0), region.centroid_xy_m) + 1.0
        for region in scheduler.regions()
    }
    base_provenance = {
        "qualified": True,
        "evidence_scope": "target_vehicle",
        "paths_safety_validated": True,
        "atlas_lineage_id": atlas.lineage_id,
        "atlas_revision": atlas.revision,
        "start_xy_m": [1.0, 0.0],
        "report_sha256": "a" * 64,
        "planner": "nav2",
        "identity_schema": "sanitation-global-navigation-costs-identity/1",
        "report_id": "b" * 16,
        "acceptance_identity_schema": "sanitation-global-navigation-acceptance-identity/1",
        "acceptance_id": "c" * 16,
        "acceptance_report_sha256": "d" * 64,
        "acceptance_qualified_for_target_vehicle": True,
        "safety_envelope_sha256": "e" * 64,
        "required_static_clearance_m": 0.6,
        "required_dynamic_clearance_m": 1.0,
    }
    with pytest.raises(ValueError, match="does not match dispatch start"):
        scheduler.dispatch(
            (0.0, 0.0),
            navigation_costs_m=costs,
            navigation_provenance=base_provenance,
            evidence_scope="target_vehicle",
        )
    with pytest.raises(ValueError, match="SHA-256"):
        scheduler.dispatch(
            (0.0, 0.0),
            navigation_costs_m=costs,
            navigation_provenance={
                **base_provenance,
                "start_xy_m": [0.0, 0.0],
                "report_sha256": "not-a-sha256",
            },
            evidence_scope="target_vehicle",
        )


def test_navigation_cost_cannot_beat_euclidean_lower_bound_or_use_stale_id() -> None:
    atlas = atlas_with_regions()
    scheduler = GlobalServiceScheduler(atlas)
    region = scheduler.regions()[0]
    with pytest.raises(ValueError, match="Euclidean lower bound"):
        scheduler.dispatch(
            (0.0, 0.0), navigation_costs_m={region.region_id: 0.0}
        )
    with pytest.raises(ValueError, match="stale or unknown"):
        scheduler.dispatch((0.0, 0.0), navigation_costs_m={"stale": 1.0})


def test_candidate_only_atlas_has_no_dispatch_target() -> None:
    base = GridConfig(
        width_m=2.0, height_m=2.0, resolution_m=1.0,
        origin_x_m=0.0, origin_y_m=0.0,
    )
    source = SemanticOccupancyGrid(base)
    source.candidate_litter_score[0, 0] = 5.0
    source.candidate_litter_hits[0, 0] = 5
    source.observed_mask[0, 0] = True
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="candidate-only")
    report = GlobalServiceScheduler(atlas).dispatch(
        (0.0, 0.0), allow_euclidean_development=True
    )
    assert report["summary"]["confirmed_region_count"] == 0
    assert report["selected_region"] is None
    assert report["next_required_stage"] == "no_confirmed_litter_regions"
