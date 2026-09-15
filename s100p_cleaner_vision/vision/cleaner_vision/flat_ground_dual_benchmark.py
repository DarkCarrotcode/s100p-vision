from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .backends.s100p_hbm_backend import S100PHbmBackend
from .board_benchmark import find_processes, sample_board_resources
from .coco_obstacles import (
    COCO80_INTERNAL_NAMES, COCO_DYNAMIC_INTERNAL_NAMES, COCODynamicObstacleBackend,
)
from .flat_ground_obstacles import FlatGroundObstacleFusionBackend
from .hbm_dataset_evaluation import _timing_summary, sha256_file


REPORT_SCHEMA = "cleaner.vision-flat-ground-dual-hbm-benchmark/1.0"


def benchmark_dual(
    litter_backend,
    obstacle_backend,
    *,
    litter_image: Path,
    obstacle_image: Path,
    warmup: int,
    iterations: int,
    required_processes: tuple[str, ...],
):
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations positive")
    obstacle_jobs = int(getattr(obstacle_backend, "hbm_jobs_per_prediction", 1))
    if obstacle_jobs < 1:
        raise ValueError("obstacle backend HBM job count must be positive")
    for _ in range(warmup):
        obstacle_backend.predict(obstacle_image)
        litter_backend.predict(litter_image)
    resources_before = sample_board_resources()
    processes_before = find_processes(required_processes)
    timings = {
        role: {stage: [] for stage in ("preprocess", "inference", "postprocess", "total")}
        for role in ("obstacle", "litter")
    }
    cycle_total = []
    first_predictions = {}
    started = time.perf_counter_ns()
    for index in range(iterations):
        cycle_started = time.perf_counter_ns()
        for role, backend, image in (
            ("obstacle", obstacle_backend, obstacle_image),
            ("litter", litter_backend, litter_image),
        ):
            detections, timing = backend.predict(image)
            for stage in timings[role]:
                timings[role][stage].append(float(timing[stage]))
            if index == 0:
                first_predictions[role] = {
                    "count": len(detections),
                    "classes": sorted({item.class_name for item in detections}),
                }
        cycle_total.append((time.perf_counter_ns() - cycle_started) / 1_000_000)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    processes_after = find_processes(required_processes)
    resources_after = sample_board_resources()
    return {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": "Litter and obstacle roles sequentially inferred on public images; the obstacle role may fuse two HBM files; not live-camera, target-accuracy, map, power, or motion qualification",
        "iterations": iterations,
        "model_jobs": iterations * (1 + obstacle_jobs),
        "obstacle_hbm_jobs_per_prediction": obstacle_jobs,
        "measured_elapsed_ms": elapsed_ms,
        "cycles_per_second": iterations * 1000 / elapsed_ms,
        "model_jobs_per_second": iterations * (1 + obstacle_jobs) * 1000 / elapsed_ms,
        "timing_ms": {
            role: {stage: _timing_summary(values) for stage, values in stages.items()}
            for role, stages in timings.items()
        },
        "cycle_total_ms": _timing_summary(cycle_total),
        "first_predictions": first_predictions,
        "process_presence": {
            "before": processes_before,
            "after": processes_after,
            "present_before_and_after": bool(required_processes) and all(
                processes_before.get(pattern) and processes_after.get(pattern)
                for pattern in required_processes
            ),
        },
        "resources": {"before": resources_before, "after": resources_after},
        "queue_policy_required": "capacity_1_drop_old_keep_latest",
        "independent_collision_sensor_required": True,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--litter-model", required=True)
    parser.add_argument("--obstacle-model", required=True)
    parser.add_argument("--dynamic-obstacle-model")
    parser.add_argument("--litter-image", required=True)
    parser.add_argument("--obstacle-image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--dynamic-confidence", type=float, default=0.05)
    parser.add_argument("--require-process", action="append", default=[])
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    litter = S100PHbmBackend(
        args.litter_model, class_names=("litter",), confidence=0.072,
        nms_iou=0.55, segmentation=False, letterbox_pad_value=114,
    )
    obstacle = S100PHbmBackend(
        args.obstacle_model,
        class_names=("static_obstacle", "dynamic_obstacle"), confidence=0.065,
        nms_iou=0.60, segmentation=True, letterbox_pad_value=114,
        included_class_names=(
            ("static_obstacle",) if args.dynamic_obstacle_model else
            ("static_obstacle", "dynamic_obstacle")
        ),
        max_detections=24 if args.dynamic_obstacle_model else 300,
    )
    if args.dynamic_obstacle_model:
        raw_dynamic = S100PHbmBackend(
            args.dynamic_obstacle_model,
            class_names=COCO80_INTERNAL_NAMES,
            confidence=args.dynamic_confidence,
            nms_iou=0.60,
            segmentation=False,
            letterbox_pad_value=114,
            included_class_names=COCO_DYNAMIC_INTERNAL_NAMES,
            max_detections=100,
        )
        obstacle = FlatGroundObstacleFusionBackend(
            obstacle,
            COCODynamicObstacleBackend(raw_dynamic),
            duplicate_iou=0.50,
        )
    report = benchmark_dual(
        litter, obstacle,
        litter_image=Path(args.litter_image).resolve(),
        obstacle_image=Path(args.obstacle_image).resolve(),
        warmup=args.warmup, iterations=args.iterations,
        required_processes=tuple(args.require_process),
    )
    report["models"] = {
        "litter": {"path": str(Path(args.litter_model).resolve()), "sha256": sha256_file(Path(args.litter_model))},
        "obstacle": {"path": str(Path(args.obstacle_model).resolve()), "sha256": sha256_file(Path(args.obstacle_model))},
    }
    if args.dynamic_obstacle_model:
        report["models"]["dynamic_obstacle"] = {
            "path": str(Path(args.dynamic_obstacle_model).resolve()),
            "sha256": sha256_file(Path(args.dynamic_obstacle_model)),
            "source_family": "Ultralytics YOLO11n COCO80",
            "source_license_notice": "AGPL-3.0; commercial distribution requires separate review/license",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": "completed", "cycles_per_second": report["cycles_per_second"],
        "model_jobs_per_second": report["model_jobs_per_second"],
        "motion_authorized": False,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
