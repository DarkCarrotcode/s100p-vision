from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.tiled_mapping import TiledSemanticMap


def template(*, resolution: float = 0.5) -> GridConfig:
    return GridConfig(
        width_m=20.0,
        height_m=20.0,
        resolution_m=resolution,
        origin_x_m=0.0,
        origin_y_m=0.0,
        static_confirmation_hits=1,
        litter_confirmation_hits=1,
    )


def local_grid(
    base: GridConfig,
    *,
    width: float,
    height: float,
    origin_x: float,
    origin_y: float,
) -> SemanticOccupancyGrid:
    return SemanticOccupancyGrid(replace(
        base,
        width_m=width,
        height_m=height,
        origin_x_m=origin_x,
        origin_y_m=origin_y,
    ))


def test_cross_tile_ingest_extract_preserves_semantic_layers_and_planner_identity() -> None:
    base = template()
    source = local_grid(base, width=4.0, height=4.0, origin_x=18.0, origin_y=-2.0)
    source.update_obstacle(
        (19.0, 0.0), [(20.5, 0.0)], dynamic=False,
        label="bin", score=0.9, timestamp_s=1.0,
    )
    source.update_litter([(19.5, 0.5)], label="leaf", score=0.9, timestamp_s=1.0)
    source.update_candidate_litter(
        [(20.5, -0.5)], label="plastic", score=0.8, timestamp_s=1.0
    )
    atlas = TiledSemanticMap(tile_size_m=20.0, grid_template=base)
    event = atlas.ingest_local_grid(source, source_id="frame-0001")

    # The source grid's geometry spans four tiles, but only three contain
    # inferred evidence and are therefore allocated.
    assert event["touched_tiles"] == [[0, 0], [1, -1], [1, 0]]
    window = atlas.extract_window((20.0, 0.0), width_m=8.0, height_m=8.0)
    assert window.grid.lineage_id == atlas.lineage_id
    assert window.grid.revision == atlas.revision
    assert window.observed_area_m2 > 0.0
    assert window.grid.static_log_odds.max() > 0.0
    assert window.grid.litter_score.max() > 0.0
    assert window.grid.candidate_litter_score.max() > 0.0
    planner = EnergyAwarePlanner(window.grid, PlannerConfig(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        extra_clearance_m=0.0,
        minimum_litter_observations=1,
    ))
    assert planner.grid.lineage_id == atlas.lineage_id


def test_latest_observed_snapshot_clears_but_unobserved_zero_does_not() -> None:
    base = template()
    first = local_grid(base, width=4.0, height=4.0, origin_x=0.0, origin_y=0.0)
    cell = first.world_to_cell(1.0, 1.0)
    assert cell is not None
    first.static_log_odds[cell] = 2.0
    first.revision = 1
    mask = np.zeros((first.rows, first.cols), dtype=bool)
    mask[cell] = True

    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(first, observed_mask=mask, source_id="occupied")
    second = local_grid(base, width=4.0, height=4.0, origin_x=0.0, origin_y=0.0)
    second.lineage_id = first.lineage_id
    second.revision = 2
    other = second.world_to_cell(3.0, 3.0)
    assert other is not None
    other_only = np.zeros_like(mask)
    other_only[other] = True
    atlas.ingest_local_grid(second, observed_mask=other_only, source_id="unrelated-clear")
    retained = atlas.extract_window((1.0, 1.0), width_m=2.0, height_m=2.0).grid
    assert retained.static_log_odds.max() == pytest.approx(2.0)

    third = local_grid(base, width=4.0, height=4.0, origin_x=0.0, origin_y=0.0)
    third.lineage_id = first.lineage_id
    third.revision = 3
    atlas.ingest_local_grid(third, observed_mask=mask, source_id="observed-clear")
    cleared = atlas.extract_window((1.0, 1.0), width_m=2.0, height_m=2.0).grid
    assert cleared.static_log_odds.max() == 0.0


def test_snapshot_replay_and_same_revision_mutation_are_rejected() -> None:
    base = template()
    source = local_grid(base, width=2.0, height=2.0, origin_x=0.0, origin_y=0.0)
    mask = np.ones((source.rows, source.cols), dtype=bool)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, observed_mask=mask, source_id="snapshot")
    with pytest.raises(ValueError, match="already ingested"):
        atlas.ingest_local_grid(source, observed_mask=mask, source_id="snapshot")
    source.static_log_odds[0, 0] = 1.0
    with pytest.raises(ValueError, match="different map content"):
        atlas.ingest_local_grid(source, observed_mask=mask, source_id="snapshot")


def test_coverage_uses_observed_cells_not_allocated_tile_envelope() -> None:
    base = template(resolution=1.0)
    source = local_grid(base, width=200.0, height=100.0, origin_x=0.0, origin_y=0.0)
    observed = np.ones((source.rows, source.cols), dtype=bool)
    atlas = TiledSemanticMap(tile_size_m=20.0, grid_template=base)
    atlas.ingest_local_grid(source, observed_mask=observed, source_id="synthetic-coverage")
    summary = atlas.coverage_summary()
    assert summary["tile_count"] == 50
    assert summary["observed_area_m2"] == pytest.approx(20_000.0)
    assert summary["allocated_area_m2"] == pytest.approx(20_000.0)
    assert summary["observed_bounds_xy_m"] == [0.0, 0.0, 200.0, 100.0]

    sparse = TiledSemanticMap(tile_size_m=20.0, grid_template=base)
    one = np.zeros_like(observed)
    one[0, 0] = True
    sparse.ingest_local_grid(source, observed_mask=one, source_id="one-cell")
    sparse_summary = sparse.coverage_summary()
    assert sparse_summary["allocated_area_m2"] == 400.0
    assert sparse_summary["observed_area_m2"] == 1.0


def test_save_load_checks_hashes_and_preserves_global_cleaning_history() -> None:
    base = template()
    source = local_grid(base, width=4.0, height=2.0, origin_x=0.0, origin_y=0.0)
    source.cleaning_commit_ids.add("clean-ack-1")
    mask = np.ones((source.rows, source.cols), dtype=bool)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, observed_mask=mask, source_id="checkpoint")

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "atlas"
        manifest_path = atlas.save(output)
        restored = TiledSemanticMap.load(output)
        assert restored.coverage_summary() == atlas.coverage_summary()
        assert restored.cleaning_commit_ids == {"clean-ack-1"}
        outside = restored.extract_window((100.0, 100.0), width_m=2.0, height_m=2.0)
        assert outside.grid.cleaning_commit_ids == {"clean-ack-1"}

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tile_path = output / manifest["tiles"][0]["observed_mask"]["path"]
        raw = bytearray(tile_path.read_bytes())
        raw[-1] ^= 1
        tile_path.write_bytes(raw)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            TiledSemanticMap.load(output)


def test_misaligned_source_is_rejected() -> None:
    base = template()
    source = local_grid(base, width=2.0, height=2.0, origin_x=0.1, origin_y=0.0)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    with pytest.raises(ValueError, match="not aligned"):
        atlas.ingest_local_grid(
            source,
            observed_mask=np.ones((source.rows, source.cols), dtype=bool),
            source_id="misaligned",
        )


def test_local_coverage_revision_allows_new_neutral_view_without_plan_revision_change() -> None:
    base = template()
    source = local_grid(base, width=2.0, height=2.0, origin_x=0.0, origin_y=0.0)
    first = np.zeros((source.rows, source.cols), dtype=bool)
    first[0, 0] = True
    assert source.record_observed_mask(first) == 1
    semantic_revision = source.revision
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="neutral-view-1")

    second = np.zeros_like(first)
    second[-1, -1] = True
    assert source.record_observed_mask(second) == 1
    assert source.revision == semantic_revision
    atlas.ingest_local_grid(source, source_id="neutral-view-2")
    assert atlas.coverage_summary()["observed_cells"] == 2


def test_cleaning_window_can_be_committed_back_and_candidate_prune_is_transactional() -> None:
    base = template()
    source = local_grid(base, width=6.0, height=2.0, origin_x=0.0, origin_y=0.0)
    source.update_litter([(1.0, 1.0)], label="leaf", score=0.9, timestamp_s=1.0)
    source.update_candidate_litter(
        [(1.0, 0.5), (5.0, 0.5)], label="plastic", score=0.8, timestamp_s=10.0
    )
    future = source.world_to_cell(5.0, 0.5)
    assert future is not None
    source.candidate_litter_last_seen_s[future] = 20.0
    observed = np.ones((source.rows, source.cols), dtype=bool)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, observed_mask=observed, source_id="initial")
    before = sum(int(np.count_nonzero(
        tile.grid.candidate_litter_score
    )) for tile in atlas.tiles.values())
    with pytest.raises(ValueError, match="precedes existing evidence"):
        atlas.prune_candidate_litter(15.0)
    after = sum(int(np.count_nonzero(
        tile.grid.candidate_litter_score
    )) for tile in atlas.tiles.values())
    assert after == before

    window = atlas.extract_window((1.0, 1.0), width_m=2.0, height_m=2.0)
    service_cell = window.grid.world_to_cell(1.0, 1.0)
    assert service_cell is not None
    service_center = window.grid.cell_to_world(*service_cell)
    cleared = window.grid.mark_litter_cleaned(
        # update_litter(point) occupies a 3x3 footprint; on this 0.5 m grid
        # the corner centres are 0.707 m from the planner's service-cell centre
        # and require a physical 0.75 m.
        service_center, 0.75,
        maximum_source_revision=atlas.revision,
        commit_id="clean-ack-2",
    )
    assert cleared > 0
    atlas.ingest_local_grid(
        window.grid,
        observed_mask=window.observed_mask,
        source_id="clean-ack-2-window",
    )
    restored = atlas.extract_window((1.0, 1.0), width_m=2.0, height_m=2.0)
    assert restored.grid.litter_score.max() == 0.0
    assert "clean-ack-2" in restored.grid.cleaning_commit_ids


def test_global_time_decays_measured_dynamic_and_expires_prediction() -> None:
    base = replace(template(), dynamic_half_life_s=1.0)
    source = local_grid(base, width=2.0, height=2.0, origin_x=0.0, origin_y=0.0)
    cell = source.world_to_cell(1.0, 1.0)
    assert cell is not None
    source.dynamic_log_odds[cell] = 2.0
    source.dynamic_prediction_log_odds[cell] = 1.0
    source.record_observed_mask(np.ones((source.rows, source.cols), dtype=bool))
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.advance_time(1.0)
    atlas.ingest_local_grid(source, source_id="dynamic-at-t1")
    atlas.advance_time(3.0)
    window = atlas.extract_window((1.0, 1.0), width_m=2.0, height_m=2.0).grid
    assert atlas.timestamp_s == 3.0
    assert float(window.dynamic_log_odds[cell]) == pytest.approx(0.5)
    assert float(window.dynamic_prediction_log_odds.max()) == 0.0
    with tempfile.TemporaryDirectory() as directory:
        atlas.save(Path(directory) / "timed-atlas")
        restored = TiledSemanticMap.load(Path(directory) / "timed-atlas")
    assert restored.timestamp_s == 3.0
    restored_window = restored.extract_window(
        (1.0, 1.0), width_m=2.0, height_m=2.0
    ).grid
    assert float(restored_window.dynamic_log_odds[cell]) == pytest.approx(0.5)
    assert float(restored_window.dynamic_prediction_log_odds.max()) == 0.0
    with pytest.raises(ValueError, match="backwards"):
        atlas.advance_time(2.9)


def test_legacy_tiled_dynamic_state_without_time_cannot_be_silently_aged() -> None:
    base = template()
    source = local_grid(base, width=2.0, height=2.0, origin_x=0.0, origin_y=0.0)
    source.dynamic_log_odds[0, 0] = 1.0
    mask = np.zeros((source.rows, source.cols), dtype=bool)
    mask[0, 0] = True
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, observed_mask=mask, source_id="legacy-no-time")
    with pytest.raises(ValueError, match="legacy tiled map"):
        atlas.advance_time(10.0)


def test_global_time_expires_inactive_candidate_and_only_unconfirmed_litter() -> None:
    base = replace(
        template(),
        litter_confirmation_hits=2,
        litter_confirmation_window_s=1.0,
        candidate_litter_ttl_s=2.0,
    )
    source = local_grid(base, width=6.0, height=2.0, origin_x=0.0, origin_y=0.0)
    source.update_candidate_litter(
        [(1.0, 1.0)], label="plastic", score=0.8, timestamp_s=1.0
    )
    source.update_litter([(3.0, 1.0)], label="leaf", score=0.8, timestamp_s=1.0)
    source.update_litter([(5.0, 1.0)], label="leaf", score=0.8, timestamp_s=1.0)
    source.update_litter([(5.0, 1.0)], label="leaf", score=0.8, timestamp_s=1.5)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.advance_time(1.5)
    atlas.ingest_local_grid(source, source_id="short-lived-evidence")
    atlas.advance_time(10.0)
    window = atlas.extract_window((3.0, 1.0), width_m=6.0, height_m=2.0).grid
    assert window.candidate_litter_score.max() == 0.0
    unconfirmed = window.world_to_cell(3.0, 1.0)
    confirmed = window.world_to_cell(5.0, 1.0)
    assert unconfirmed is not None and confirmed is not None
    assert int(window.litter_hits[unconfirmed]) == 0
    assert int(window.litter_hits[confirmed]) >= 2
    assert float(window.litter_score[confirmed]) > 0.0


def test_advance_time_validates_all_short_lived_layers_before_mutation() -> None:
    base = template()
    source = local_grid(base, width=4.0, height=2.0, origin_x=0.0, origin_y=0.0)
    source.update_candidate_litter(
        [(1.0, 1.0)], label="plastic", score=0.8, timestamp_s=1.0
    )
    source.update_litter([(3.0, 1.0)], label="leaf", score=0.8, timestamp_s=20.0)
    atlas = TiledSemanticMap(tile_size_m=2.0, grid_template=base)
    atlas.ingest_local_grid(source, source_id="mixed-times")
    before = atlas.extract_window((2.0, 1.0), width_m=4.0, height_m=2.0).grid
    with pytest.raises(ValueError, match="precedes existing litter"):
        atlas.advance_time(10.0)
    after = atlas.extract_window((2.0, 1.0), width_m=4.0, height_m=2.0).grid
    np.testing.assert_array_equal(after.candidate_litter_score, before.candidate_litter_score)
    assert atlas.timestamp_s is None
