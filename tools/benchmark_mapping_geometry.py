from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.geometry import CameraModel, GroundPlane, Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.pipeline import PerceptionPipeline
from sanitation_vision.types import Detection


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return ordered[index]


def make_detections(count: int, *, polygons: bool) -> list[Detection]:
    detections = []
    for index in range(count):
        center_x = 55.0 + float((index * 53) % 530)
        bottom_y = 350.0 + float((index * 31) % 105)
        half_width = 15.0 + float(index % 4) * 12.0
        height = 38.0 + float(index % 5) * 5.0
        x1, x2 = center_x - half_width, center_x + half_width
        y1, y2 = bottom_y - height, bottom_y
        contour: tuple[tuple[float, float], ...] = ()
        if polygons:
            points = []
            for sample in range(24):
                angle = 2.0 * math.pi * sample / 24.0
                x = center_x + half_width * math.cos(angle)
                # Add a deterministic asymmetric lower edge so the sampled
                # envelope contains more information than three box points.
                y = y1 + height * 0.5 + height * 0.5 * math.sin(angle)
                if math.sin(angle) > 0.0:
                    y += 3.0 * math.sin(3.0 * angle + index)
                points.append((x, min(479.0, max(0.0, y))))
            contour = tuple(points)
        detections.append(Detection(
            label="person",
            score=0.90,
            bbox_xyxy=(x1, y1, x2, y2),
            polygon=contour,
            dynamic=True,
            track_id=index,
        ))
    return detections


def run_case(count: int, polygons: bool, iterations: int) -> dict:
    camera = CameraModel(
        640, 480, 450.0, 450.0, 320.0, 240.0,
        1.0, 25.0, 20.0,
    )
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=40.0,
        height_m=40.0,
        resolution_m=0.1,
        origin_x_m=-10.0,
        origin_y_m=-20.0,
    ))
    pipeline = PerceptionPipeline(camera, grid)
    detections = make_detections(count, polygons=polygons)
    pose = Pose2D()
    plane = GroundPlane()
    latencies_ms = []
    accepted = []
    for iteration in range(iterations + 1):
        started = time.perf_counter()
        accepted = pipeline.process(
            detections,
            pose,
            elapsed_s=0.1,
            ground_plane=plane,
            timestamp_s=iteration * 0.1,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if iteration:
            latencies_ms.append(elapsed_ms)
    contact_counts = [len(row["contact_map_xy_m"]) for row in accepted]
    shadow_counts = [int(row["occlusion_shadow_cells"]) for row in accepted]
    return {
        "detections": count,
        "geometry": "polygon_lower_envelope" if polygons else "bbox_three_point",
        "iterations_excluding_warmup": iterations,
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": percentile(latencies_ms, 0.95),
            "maximum": max(latencies_ms),
        },
        "accepted": len(accepted),
        "contact_points": {
            "minimum_per_instance": min(contact_counts, default=0),
            "maximum_per_instance": max(contact_counts, default=0),
            "total": sum(contact_counts),
        },
        "summed_per_instance_shadow_cells": sum(shadow_counts),
        "dynamic_nonzero_cells": int((grid.dynamic_log_odds != 0.0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark timestamped obstacle contact geometry and occlusion mapping"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--counts", default="10,30,100")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    counts = [int(value) for value in args.counts.split(",")]
    if not counts or any(value < 1 for value in counts):
        raise SystemExit("--counts must contain positive integers")
    if args.iterations < 1:
        raise SystemExit("--iterations must be positive")

    cases = []
    for count in counts:
        box = run_case(count, False, args.iterations)
        polygon = run_case(count, True, args.iterations)
        cases.append({
            "detections": count,
            "bbox": box,
            "polygon": polygon,
            "polygon_to_bbox_mean_latency_ratio": (
                polygon["latency_ms"]["mean"] / box["latency_ms"]["mean"]
            ),
        })
    payload = {
        "schema": "sanitation-mapping-geometry-benchmark/1",
        "host_runtime": "CPython; workstation measurement",
        "grid": {
            "width_m": 40.0,
            "height_m": 40.0,
            "resolution_m": 0.1,
            "cells": 160000,
        },
        "cases": cases,
        "scope": (
            "Measures CPU geometry, projection, occupancy fusion and occlusion-shadow work after model "
            "inference. It is not an S100P measurement and excludes detector/HBM/Qwen latency."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
