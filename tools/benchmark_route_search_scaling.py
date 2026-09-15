from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import CleaningTarget, EnergyAwarePlanner, PlannerConfig


POINTS = (
    (5.0, 6.0),
    (4.0, 2.0),
    (5.0, -2.0),
    (2.0, -6.0),
    (-3.0, -5.0),
    (-5.0, 0.0),
    (-2.0, 5.0),
)


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return ordered[index]


def make_targets(grid: SemanticOccupancyGrid, count: int) -> list[CleaningTarget]:
    targets = []
    for target_id, point in enumerate(POINTS[:count]):
        cell = grid.world_to_cell(*point)
        if cell is None:
            raise RuntimeError(f"benchmark point lies outside grid: {point}")
        x_m, y_m = grid.cell_to_world(*cell)
        targets.append(CleaningTarget(target_id, *cell, x_m, y_m, 1.0, 1))
    return targets


def run_case(
    grid: SemanticOccupancyGrid,
    targets: list[CleaningTarget],
    mode: str,
    iterations: int,
) -> dict:
    elapsed_ms = []
    plan = None
    for _ in range(iterations):
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.01,
            route_search_mode=mode,
            route_exact_max_targets=len(POINTS),
            route_beam_width=4,
            target_reward_weight=0.0,
            time_priority_wh_per_s=0.02,
        ))
        planner.extract_targets = lambda rows=targets: rows
        started = time.perf_counter()
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
    assert plan is not None
    return {
        "latency_ms": {
            "mean": statistics.fmean(elapsed_ms),
            "median": statistics.median(elapsed_ms),
            "minimum": min(elapsed_ms),
            "maximum": max(elapsed_ms),
            "p95": percentile(elapsed_ms, 0.95),
        },
        "route": plan.to_dict()["summary"],
        "route_search": plan.route_search,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure beam-versus-exact route-search scaling on fixed service points"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-targets", type=int, default=3)
    parser.add_argument("--maximum-targets", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.minimum_targets <= args.maximum_targets <= len(POINTS):
        raise SystemExit(f"target range must lie within 1..{len(POINTS)}")
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")

    grid = SemanticOccupancyGrid(GridConfig(
        width_m=16.0,
        height_m=16.0,
        resolution_m=0.25,
        origin_x_m=-8.0,
        origin_y_m=-8.0,
    ))
    cases = []
    for count in range(args.minimum_targets, args.maximum_targets + 1):
        targets = make_targets(grid, count)
        beam = run_case(grid, targets, "beam", args.iterations)
        exact = run_case(grid, targets, "exact", args.iterations)
        beam_objective = beam["route"]["optimization_score"]
        exact_objective = exact["route"]["optimization_score"]
        cases.append({
            "target_count": count,
            "beam4": beam,
            "exact": exact,
            "exact_objective_improvement_fraction": (
                0.0 if beam_objective == 0.0
                else 1.0 - exact_objective / beam_objective
            ),
            "exact_to_beam_mean_latency_ratio": (
                exact["latency_ms"]["mean"] / beam["latency_ms"]["mean"]
            ),
        })

    payload = {
        "schema": "sanitation-route-search-scaling/1",
        "iterations_per_mode_and_count": args.iterations,
        "grid": {
            "width_m": grid.config.width_m,
            "height_m": grid.config.height_m,
            "resolution_m": grid.config.resolution_m,
            "obstacles": "none",
        },
        "configuration": {
            "beam_width": 4,
            "target_reward_weight": 0.0,
            "time_priority_wh_per_s": 0.02,
            "cleaning_radius_m": 0.01,
        },
        "cases": cases,
        "scope": (
            "Host-side deterministic algorithm scaling benchmark. It includes A* leg generation and "
            "command/energy construction but is not an S100P board measurement. Exact optimality is "
            "limited to the fixed extracted targets and deterministic A* leg policy."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
