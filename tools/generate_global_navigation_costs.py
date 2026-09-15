#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from sanitation_vision.global_navigation import (
    AtlasGridNavigationConfig,
    AtlasGridNavigationPlanner,
)
from sanitation_vision.tiled_mapping import TiledSemanticMap


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate collision-aware development navigation costs from a tiled atlas"
    )
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--pose-x", type=float, required=True)
    parser.add_argument("--pose-y", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--render")
    parser.add_argument("--litter-threshold", type=float, default=0.40)
    parser.add_argument("--minimum-litter-observations", type=int, default=2)
    parser.add_argument("--obstacle-probability", type=float, default=0.62)
    parser.add_argument("--static-clearance", type=float, default=0.60)
    parser.add_argument("--dynamic-clearance", type=float, default=1.00)
    parser.add_argument("--near-obstacle-margin", type=float, default=0.30)
    parser.add_argument("--near-obstacle-cost-per-m", type=float, default=0.65)
    parser.add_argument("--goal-tolerance", type=float, default=0.50)
    parser.add_argument("--bounds-margin", type=float, default=2.0)
    parser.add_argument("--maximum-window-cells", type=int, default=2_000_000)
    parser.add_argument("--maximum-expansions", type=int, default=2_000_000)
    parser.add_argument(
        "--search-strategy",
        choices=("auto", "dijkstra", "astar_per_region"),
        default="auto",
    )
    parser.add_argument("--astar-region-limit", type=int, default=4)
    parser.add_argument(
        "--allow-unknown-development",
        action="store_true",
        help="allow unknown cells with a penalty; development only",
    )
    parser.add_argument("--unknown-cost-per-m", type=float, default=3.0)
    args = parser.parse_args()

    atlas_path = Path(args.atlas).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite navigation report: {output_path}")
    if args.render and Path(args.render).resolve().exists():
        raise FileExistsError(
            f"refusing to overwrite navigation rendering: {Path(args.render).resolve()}"
        )
    load_started = time.perf_counter()
    atlas = TiledSemanticMap.load(atlas_path)
    load_ms = (time.perf_counter() - load_started) * 1000.0
    regions_started = time.perf_counter()
    regions = atlas.confirmed_litter_regions(
        litter_threshold=args.litter_threshold,
        minimum_litter_observations=args.minimum_litter_observations,
    )
    regions_ms = (time.perf_counter() - regions_started) * 1000.0
    planner = AtlasGridNavigationPlanner(atlas, AtlasGridNavigationConfig(
        obstacle_probability=args.obstacle_probability,
        static_clearance_m=args.static_clearance,
        dynamic_clearance_m=args.dynamic_clearance,
        near_obstacle_margin_m=args.near_obstacle_margin,
        near_obstacle_cost_per_m=args.near_obstacle_cost_per_m,
        unknown_policy=(
            "penalized_development" if args.allow_unknown_development else "blocked"
        ),
        unknown_cost_per_m=args.unknown_cost_per_m,
        goal_tolerance_m=args.goal_tolerance,
        bounds_margin_m=args.bounds_margin,
        maximum_window_cells=args.maximum_window_cells,
        maximum_expansions=args.maximum_expansions,
        search_strategy=args.search_strategy,
        astar_region_limit=args.astar_region_limit,
        provenance={
            "source": "tiled_atlas_software_planner",
            "atlas_manifest_path": str(atlas_path / "manifest.json"),
            "atlas_manifest_sha256": sha256(atlas_path / "manifest.json"),
        },
    ))
    planning_started = time.perf_counter()
    report = planner.plan_costs((args.pose_x, args.pose_y), regions)
    planning_ms = (time.perf_counter() - planning_started) * 1000.0
    report["runtime_diagnostic"] = {
        "atlas_load_ms": load_ms,
        "region_extraction_ms": regions_ms,
        "planning_ms": planning_ms,
        "render_ms": None,
        "environment": "current_development_host",
        "note": "single wall-clock diagnostic; not S100P or target-vehicle evidence",
    }
    report["report_id"] = planner.computed_report_id(report)
    planner.verify_report_id(report)
    if args.render:
        render_started = time.perf_counter()
        render_path = Path(args.render).resolve()
        planner.render(report, render_path)
        report["runtime_diagnostic"]["render_ms"] = (
            time.perf_counter() - render_started
        ) * 1000.0
        report["artifacts"] = {
            "render": {
                "path": str(render_path),
                "bytes": render_path.stat().st_size,
                "sha256": sha256(render_path),
            }
        }
        report["report_id"] = planner.computed_report_id(report)
        planner.verify_report_id(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "report_id": report["report_id"],
        "region_count": len(regions),
        "reachable_count": sum(value is not None for value in report["costs_m"].values()),
        "expanded_cells": report["search"]["expanded_cells"],
        "truncated": report["search"]["truncated"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
