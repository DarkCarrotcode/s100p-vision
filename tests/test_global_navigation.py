from __future__ import annotations

from dataclasses import replace
import math

import pytest

from sanitation_vision.global_navigation import (
    AtlasGridNavigationConfig,
    AtlasGridNavigationPlanner,
)
from sanitation_vision.global_planning import GlobalServiceScheduler
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.tiled_mapping import TiledSemanticMap


def navigation_atlas(*, gap: bool = True, unknown_stripe: bool = False) -> TiledSemanticMap:
    base = GridConfig(
        width_m=4.0,
        height_m=4.0,
        resolution_m=0.5,
        origin_x_m=0.0,
        origin_y_m=0.0,
        litter_confirmation_hits=2,
    )
    source = SemanticOccupancyGrid(replace(base, width_m=12.0, height_m=8.0))
    source.observed_mask[:] = True
    wall_col = source.world_to_cell(6.25, 1.25)[1]
    for row in range(source.rows):
        y_m = source.cell_to_world(row, wall_col)[1]
        if gap and 5.5 <= y_m <= 6.5:
            continue
        source.static_log_odds[row, wall_col] = 4.0
        source.static_hits[row, wall_col] = 2
    for x_m, y_m, score in ((10.25, 1.25, 3.0), (2.25, 6.25, 0.8)):
        cell = source.world_to_cell(x_m, y_m)
        assert cell is not None
        source.litter_score[cell] = score
        source.litter_hits[cell] = 2
        source.litter_revision[cell] = 1
    if unknown_stripe:
        stripe_col = source.world_to_cell(4.25, 1.25)[1]
        source.observed_mask[:, stripe_col] = False
    source.revision = 1
    source.coverage_revision = 1
    atlas = TiledSemanticMap(tile_size_m=4.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="navigation-scene")
    return atlas


def development_config(**overrides: object) -> AtlasGridNavigationConfig:
    values = {
        "static_clearance_m": 0.0,
        "dynamic_clearance_m": 0.,
        "near_obstacle_margin_m": 0.0,
        "near_obstacle_cost_per_m": 0.0,
        "goal_tolerance_m": 0.0,
        "bounds_margin_m": 0.5,
    }
    values.update(overrides)
    return AtlasGridNavigationConfig(**values)


def test_atlas_navigation_routes_around_known_wall_and_feeds_scheduler() -> None:
    atlas = navigation_atlas(gap=True)
    regions = atlas.confirmed_litter_regions()
    planner = AtlasGridNavigationPlanner(atlas, development_config())
    start = (1.25, 1.25)
    report = planner.plan_costs(start, regions)
    far = max(regions, key=lambda region: region.centroid_xy_m[0])
    near = min(regions, key=lambda region: region.centroid_xy_m[0])

    assert report["costs_m"][far.region_id] is not None
    assert report["costs_m"][far.region_id] > math.dist(start, far.centroid_xy_m) + 3.0
    assert report["paths"][far.region_id]["status"] == "reachable"
    assert report["search"]["truncated"] is False
    assert report["provenance"]["qualified"] is False
    assert report["provenance"]["paths_safety_validated"] is False
    planner.verify_report_id(report)

    dispatch = GlobalServiceScheduler(atlas).dispatch(
        start,
        navigation_costs_m=report["costs_m"],
        navigation_provenance=report["provenance"],
        evidence_scope="development",
    )
    assert dispatch["selected_region"]["region_id"] == near.region_id
    assert dispatch["motion_authorized"] is False


def test_solid_known_wall_marks_far_region_unreachable() -> None:
    atlas = navigation_atlas(gap=False)
    regions = atlas.confirmed_litter_regions()
    report = AtlasGridNavigationPlanner(atlas, development_config()).plan_costs(
        (1.25, 1.25), regions
    )
    far = max(regions, key=lambda region: region.centroid_xy_m[0])
    near = min(regions, key=lambda region: region.centroid_xy_m[0])
    assert report["costs_m"][far.region_id] is None
    assert report["paths"][far.region_id]["status"] == "unreachable"
    assert report["costs_m"][near.region_id] is not None


def test_unknown_space_is_blocked_by_default_and_explicitly_penalized_only_in_development() -> None:
    atlas = navigation_atlas(gap=True, unknown_stripe=True)
    regions = atlas.confirmed_litter_regions()
    far = max(regions, key=lambda region: region.centroid_xy_m[0])
    blocked_report = AtlasGridNavigationPlanner(
        atlas, development_config(unknown_policy="blocked")
    ).plan_costs((1.25, 1.25), regions)
    assert blocked_report["costs_m"][far.region_id] is None

    allowed_report = AtlasGridNavigationPlanner(
        atlas,
        development_config(
            unknown_policy="penalized_development",
            unknown_cost_per_m=5.0,
        ),
    ).plan_costs((1.25, 1.25), regions)
    assert allowed_report["costs_m"][far.region_id] is not None
    assert allowed_report["paths"][far.region_id]["weighted_search_cost"] > (
        allowed_report["paths"][far.region_id]["grid_path_length_m"]
    )


def test_navigation_report_identity_detects_tampering() -> None:
    atlas = navigation_atlas()
    planner = AtlasGridNavigationPlanner(atlas, development_config())
    report = planner.plan_costs((1.25, 1.25), atlas.confirmed_litter_regions())
    planner.verify_report_id(report)
    first = next(iter(report["costs_m"]))
    report["costs_m"][first] = 0.0
    with pytest.raises(ValueError, match="does not match"):
        planner.verify_report_id(report)


def test_auto_uses_astar_for_few_regions_and_matches_dijkstra_costs() -> None:
    atlas = navigation_atlas()
    regions = atlas.confirmed_litter_regions()
    strategy_options = {
        "near_obstacle_margin_m": 0.5,
        "near_obstacle_cost_per_m": 0.7,
    }
    astar = AtlasGridNavigationPlanner(
        atlas,
        development_config(search_strategy="astar_per_region", **strategy_options),
    ).plan_costs((1.25, 1.25), regions)
    dijkstra = AtlasGridNavigationPlanner(
        atlas,
        development_config(search_strategy="dijkstra", **strategy_options),
    ).plan_costs((1.25, 1.25), regions)
    automatic = AtlasGridNavigationPlanner(
        atlas, development_config(search_strategy="auto", astar_region_limit=4)
    ).plan_costs((1.25, 1.25), regions)
    fallback = AtlasGridNavigationPlanner(
        atlas, development_config(search_strategy="auto", astar_region_limit=1)
    ).plan_costs((1.25, 1.25), regions)

    assert "astar" in astar["search"]["algorithm"]
    assert "astar" in automatic["search"]["algorithm"]
    assert "dijkstra" in dijkstra["search"]["algorithm"]
    assert "dijkstra" in fallback["search"]["algorithm"]
    assert astar["costs_m"] == pytest.approx(dijkstra["costs_m"])
    for region in regions:
        assert astar["paths"][region.region_id]["weighted_search_cost"] == pytest.approx(
            dijkstra["paths"][region.region_id]["weighted_search_cost"]
        )
    assert astar["search"]["expanded_cells"] < dijkstra["search"]["expanded_cells"]


def test_navigation_refuses_unknown_or_obstacle_start_and_window_explosion() -> None:
    atlas = navigation_atlas(unknown_stripe=True)
    planner = AtlasGridNavigationPlanner(atlas, development_config())
    with pytest.raises(ValueError, match="blocked or unknown"):
        planner.plan_costs((4.25, 1.25), atlas.confirmed_litter_regions())
    tiny_limit = AtlasGridNavigationPlanner(
        atlas, development_config(maximum_window_cells=10)
    )
    with pytest.raises(ValueError, match="maximum_window_cells"):
        tiny_limit.plan_costs((1.25, 1.25), atlas.confirmed_litter_regions())


def test_navigation_search_cap_is_reported_without_false_reachability() -> None:
    atlas = navigation_atlas()
    planner = AtlasGridNavigationPlanner(
        atlas, development_config(maximum_expansions=1)
    )
    report = planner.plan_costs((1.25, 1.25), atlas.confirmed_litter_regions())
    assert report["search"]["truncated"] is True
    assert all(value is None for value in report["costs_m"].values())
    assert all(path["status"] == "search_truncated" for path in report["paths"].values())
