#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.tiled_mapping import TiledSemanticMap


def lawnmower_coverage_mask(
    grid: SemanticOccupancyGrid,
    *,
    swath_m: float,
    lane_spacing_m: float,
) -> tuple[np.ndarray, list[tuple[float, float]], float]:
    if swath_m <= 0.0 or lane_spacing_m <= 0.0 or lane_spacing_m > swath_m:
        raise ValueError("lane spacing must be positive and no wider than the sensor swath")
    mask = np.zeros((grid.rows, grid.cols), dtype=bool)
    radius_cells = int(math.ceil(swath_m / (2.0 * grid.config.resolution_m)))
    lane_step = max(1, int(math.floor(lane_spacing_m / grid.config.resolution_m)))
    points: list[tuple[float, float]] = []
    direction = 1
    route_length = 0.0
    previous: tuple[float, float] | None = None
    y_indices = list(range(0, grid.rows, lane_step))
    if y_indices[-1] != grid.rows - 1:
        y_indices.append(grid.rows - 1)
    for lane_number, y_from_bottom in enumerate(y_indices):
        row = grid.rows - 1 - y_from_bottom
        col_sequence = (0, grid.cols - 1) if direction > 0 else (grid.cols - 1, 0)
        for col in col_sequence:
            point = grid.cell_to_world(row, col)
            points.append(point)
            if previous is not None:
                route_length += math.dist(previous, point)
            previous = point
        row0 = max(0, row - radius_cells)
        row1 = min(grid.rows, row + radius_cells + 1)
        mask[row0:row1, :] = True
        direction *= -1
    return mask, points, route_length


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a synthetic >=20,000 m2 tiled-map capability regression"
    )
    parser.add_argument("--output", default="output/tiled_global_map_demo_v1")
    parser.add_argument("--width-m", type=float, default=200.0)
    parser.add_argument("--height-m", type=float, default=100.0)
    parser.add_argument("--resolution-m", type=float, default=0.2)
    parser.add_argument("--tile-size-m", type=float, default=20.0)
    parser.add_argument("--sensor-swath-m", type=float, default=10.0)
    parser.add_argument("--lane-spacing-m", type=float, default=9.0)
    args = parser.parse_args()
    if args.width_m * args.height_m < 20_000.0:
        raise ValueError("demo footprint must be at least 20,000 m2")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    map_directory = output / "atlas"
    if map_directory.exists():
        raise FileExistsError(f"refusing to overwrite existing atlas: {map_directory}")
    base = GridConfig(
        width_m=args.tile_size_m,
        height_m=args.tile_size_m,
        resolution_m=args.resolution_m,
        origin_x_m=0.0,
        origin_y_m=0.0,
        static_confirmation_hits=1,
        litter_confirmation_hits=2,
    )
    source = SemanticOccupancyGrid(replace(
        base,
        width_m=args.width_m,
        height_m=args.height_m,
    ))
    observed_mask, route, route_length_m = lawnmower_coverage_mask(
        source,
        swath_m=args.sensor_swath_m,
        lane_spacing_m=args.lane_spacing_m,
    )
    source.static_log_odds[observed_mask] = math.log(
        base.free_probability / (1.0 - base.free_probability)
    )
    # Add a confirmed static bin and a two-frame sweepable target near the
    # extracted planning window.  Candidate-only evidence remains isolated.
    source.update_obstacle(
        (94.0, 50.0),
        [(99.5, 48.0), (99.5, 48.5), (99.5, 49.0)],
        dynamic=False,
        label="trash_bin",
        score=0.95,
        timestamp_s=1.0,
    )
    source.update_litter([(104.0, 51.0)], label="fallen_leaf", score=0.92, timestamp_s=1.0)
    source.update_litter([(104.1, 51.0)], label="fallen_leaf", score=0.91, timestamp_s=1.2)
    source.update_candidate_litter(
        [(97.0, 53.0)], label="plastic_candidate", score=0.80, timestamp_s=1.2
    )
    evidence_mask = TiledSemanticMap.infer_observed_mask(source)
    observed_mask |= evidence_mask

    atlas = TiledSemanticMap(tile_size_m=args.tile_size_m, grid_template=base)
    ingest_start = time.perf_counter()
    ingest = atlas.ingest_local_grid(
        source,
        observed_mask=observed_mask,
        source_id="synthetic-lawnmower-coverage-v1",
    )
    ingest_ms = (time.perf_counter() - ingest_start) * 1000.0
    save_start = time.perf_counter()
    atlas.save(map_directory)
    save_ms = (time.perf_counter() - save_start) * 1000.0
    load_start = time.perf_counter()
    restored = TiledSemanticMap.load(map_directory)
    load_ms = (time.perf_counter() - load_start) * 1000.0
    coverage = restored.coverage_summary()
    extract_start = time.perf_counter()
    local_window = restored.extract_window(
        (100.0, 50.0), width_m=40.0, height_m=40.0
    )
    extract_ms = (time.perf_counter() - extract_start) * 1000.0
    grid_path = output / "planning_window.npz"
    image_path = output / "planning_window.png"
    local_window.grid.save(str(grid_path))
    local_window.grid.render(str(image_path))
    planner = EnergyAwarePlanner(
        local_window.grid,
        PlannerConfig(
            vehicle_radius_m=0.35,
            safety_margin_m=0.25,
            minimum_litter_observations=2,
            maximum_targets=8,
        ),
    )
    plan_start = time.perf_counter()
    plan = planner.plan(Pose2D(92.0, 50.0, 0.0))
    plan_ms = (time.perf_counter() - plan_start) * 1000.0
    plan_path = output / "local_plan.json"
    plan_path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    planner.render_plan(plan, str(output / "local_plan.png"), scale=2)

    source.render(str(output / "global_coverage_overview.png"))
    overview = Image.open(output / "global_coverage_overview.png").convert("RGB")
    draw = ImageDraw.Draw(overview)
    route_pixels = []
    for x_m, y_m in route:
        cell = source.world_to_cell(x_m, y_m)
        if cell is not None:
            route_pixels.append((cell[1], cell[0]))
    if len(route_pixels) >= 2:
        draw.line(route_pixels, fill=(35, 105, 210), width=2)
    window_corners = [
        source.world_to_cell(80.0, 30.0),
        source.world_to_cell(119.8, 69.8),
    ]
    if all(corner is not None for corner in window_corners):
        top = min(window_corners[0][0], window_corners[1][0])
        bottom = max(window_corners[0][0], window_corners[1][0])
        left = min(window_corners[0][1], window_corners[1][1])
        right = max(window_corners[0][1], window_corners[1][1])
        draw.rectangle((left, top, right, bottom), outline=(145, 40, 180), width=3)
    overview.save(output / "global_coverage_overview.png")

    report = {
        "schema": "sanitation-tiled-global-map-demo/1",
        "evidence_scope": "synthetic_software_regression",
        "competition_area_requirement_m2": 20_000.0,
        "checks": {
            "observed_area_reaches_20000_m2": coverage["observed_area_m2"] >= 20_000.0,
            "manifest_integrity_reload_passed": restored.lineage_id == atlas.lineage_id,
            "local_window_binds_global_history": (
                local_window.grid.lineage_id == atlas.lineage_id
                and local_window.grid.revision == atlas.revision
            ),
            "candidate_layer_not_promoted": (
                float(local_window.grid.candidate_litter_score.max()) > 0.0
                and len(plan.legs) == 1
            ),
            "observed_free_space_is_explicit": int(np.count_nonzero(
                local_window.observed_mask & (local_window.grid.static_log_odds < 0.0)
            )) > 0,
        },
        "coverage": coverage,
        "synthetic_route": {
            "waypoint_count": len(route),
            "route_length_m": route_length_m,
            "sensor_swath_m": args.sensor_swath_m,
            "lane_spacing_m": args.lane_spacing_m,
            "footprint_area_m2": args.width_m * args.height_m,
        },
        "ingest": ingest,
        "workstation_resource_diagnostic": {
            "atlas_numpy_payload_bytes": restored.estimated_resident_bytes(),
            "atlas_disk_bytes": sum(
                path.stat().st_size for path in map_directory.rglob("*") if path.is_file()
            ),
            "ingest_ms": ingest_ms,
            "save_ms": save_ms,
            "load_ms": load_ms,
            "extract_40m_window_ms": extract_ms,
            "plan_40m_window_ms": plan_ms,
            "note": "One workstation run; not an S100P latency or memory measurement.",
        },
        "local_window": {
            "bounds_xy_m": list(local_window.bounds_xy_m),
            "observed_area_m2": local_window.observed_area_m2,
            "confirmed_litter_targets": len(plan.legs),
            "path_length_m": plan.path_length_m,
            "plan_id": plan.plan_id,
        },
        "limitations": [
            "This is a synthetic map-storage, integrity and local-planning regression.",
            "It is not evidence of real SLAM coverage, loop-closure accuracy or <=50 mm localization.",
            "The obstacle and litter placements are synthetic and do not prove perception accuracy.",
        ],
    }
    if not all(report["checks"].values()):
        raise RuntimeError(f"tiled global map demo checks failed: {report['checks']}")
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), **report}, indent=2))


if __name__ == "__main__":
    main()
