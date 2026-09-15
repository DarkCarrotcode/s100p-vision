from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import SemanticOccupancyGrid
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark deterministic semantic-grid route planning")
    parser.add_argument("--grid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--pose-x", type=float, default=0.0)
    parser.add_argument("--pose-y", type=float, default=0.0)
    parser.add_argument("--pose-yaw", type=float, default=0.0)
    parser.add_argument("--route-beam-width", type=int, default=4)
    parser.add_argument("--route-search-mode", choices=("auto", "beam", "exact"), default="auto")
    parser.add_argument("--route-exact-max-targets", type=int, default=4)
    parser.add_argument("--time-priority", type=float, default=0.02)
    args = parser.parse_args()
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")

    grid = SemanticOccupancyGrid.load(args.grid)
    pose = Pose2D(args.pose_x, args.pose_y, args.pose_yaw)
    latencies_ms: list[float] = []
    route = None
    for _ in range(args.iterations):
        started = time.perf_counter()
        route = EnergyAwarePlanner(grid, PlannerConfig(
            route_beam_width=args.route_beam_width,
            route_search_mode=args.route_search_mode,
            route_exact_max_targets=args.route_exact_max_targets,
            time_priority_wh_per_s=args.time_priority,
        )).plan(pose)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    assert route is not None
    payload = {
        "grid": str(Path(args.grid).resolve()),
        "iterations": args.iterations,
        "route_beam_width": args.route_beam_width,
        "route_search_mode": args.route_search_mode,
        "route_exact_max_targets": args.route_exact_max_targets,
        "time_priority_wh_per_s": args.time_priority,
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": percentile(latencies_ms, 0.95),
            "p99": percentile(latencies_ms, 0.99),
        },
        "route": route.to_dict()["summary"],
        "route_search": route.route_search,
        "note": "Energy uses configurable coefficients and requires BMS calibration on the vehicle.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
