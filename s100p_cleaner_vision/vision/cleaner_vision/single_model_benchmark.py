from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Iterable

from .backends.s100p_hbm_backend import S100PHbmBackend
from .board_benchmark import find_processes, sample_board_resources
from .replay import iter_images


REPORT_SCHEMA = "cleaner.vision-s100p-single-hbm-benchmark/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[max(0, math.ceil(fraction * len(ordered)) - 1)])


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    finite = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0.0 for value in finite):
        raise ValueError("timings must be finite and nonnegative")
    return {
        "count": len(finite),
        "mean_ms": float(statistics.fmean(finite)) if finite else None,
        "p50_ms": _percentile(finite, 0.50),
        "p95_ms": _percentile(finite, 0.95),
        "p99_ms": _percentile(finite, 0.99),
        "max_ms": max(finite) if finite else None,
    }


def _detection_row(detection: Any) -> dict[str, Any]:
    return {
        "class_id": int(detection.class_id),
        "class_name": str(detection.class_name),
        "score": float(detection.score),
        "bbox_xyxy_px": [float(value) for value in detection.bbox_xyxy_px],
        "polygon_xy_px": [
            [float(point[0]), float(point[1])]
            for point in detection.polygon_xy_px
        ],
    }


def run_single_model_benchmark(
    backend: Any,
    images: list[Path],
    *,
    warmup: int,
    iterations: int,
    required_processes: Iterable[str] = (),
) -> dict[str, Any]:
    if not images:
        raise ValueError("at least one replay image is required")
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations must be positive")

    required = tuple(str(value).strip() for value in required_processes if str(value).strip())
    resources_before = sample_board_resources()
    processes_before = find_processes(required)
    warmup_timings: list[float] = []
    for index in range(warmup):
        _, timing = backend.predict(images[index % len(images)])
        warmup_timings.append(float(timing["total"]))

    stage_timings: dict[str, list[float]] = {
        "preprocess": [],
        "inference": [],
        "postprocess": [],
        "total": [],
    }
    first_pass: dict[str, dict[str, Any]] = {}
    started_ns = time.perf_counter_ns()
    for index in range(iterations):
        image = images[index % len(images)]
        detections, timing = backend.predict(image)
        for stage in stage_timings:
            if stage not in timing:
                raise ValueError(f"backend timing is missing {stage!r}")
            stage_timings[stage].append(float(timing[stage]))
        key = str(image)
        if key not in first_pass:
            first_pass[key] = {
                "path": key,
                "sha256": _sha256(image),
                "detections": [_detection_row(item) for item in detections],
            }
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    processes_after = find_processes(required)
    resources_after = sample_board_resources()
    all_required_present = bool(required) and all(
        processes_before.get(pattern) and processes_after.get(pattern)
        for pattern in required
    )
    return {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "claim_scope": (
            "S100P public-dataset HBM replay and timing only; not target-camera "
            "accuracy, power, map, or motion qualification"
        ),
        "model": {
            "name": backend.model_info.name,
            "sha256": backend.model_info.sha256,
            "runtime": backend.model_info.runtime,
            "input_size_wh": [
                int(backend.model_info.input_width),
                int(backend.model_info.input_height),
            ],
            "runtime_contract": backend._detector.runtime_contract(),
        },
        "warmup": _summary(warmup_timings),
        "iterations": iterations,
        "unique_images": len(first_pass),
        "timing_ms": {
            stage: _summary(values) for stage, values in stage_timings.items()
        },
        "measured_loop_elapsed_ms": elapsed_ms,
        "measured_loop_fps": iterations * 1000.0 / elapsed_ms,
        "first_pass_predictions": list(first_pass.values()),
        "required_process_patterns": list(required),
        "process_presence": {
            "before": processes_before,
            "after": processes_after,
            "present_before_and_after": all_required_present,
        },
        "resources": {
            "before": resources_before,
            "after": resources_after,
        },
        "qualification_updated": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark one final S100P HBM on bounded image replays"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--class-name", action="append", default=[])
    parser.add_argument("--confidence", type=float, default=0.11)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--segmentation", action="store_true")
    parser.add_argument("--letterbox-pad-value", type=int, default=114)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--require-process", action="append", default=[])
    args = parser.parse_args()
    if not 0 <= args.letterbox_pad_value <= 255:
        parser.error("--letterbox-pad-value must be in [0, 255]")

    images: list[Path] = []
    for source in args.input:
        images.extend(iter_images(Path(source).resolve()))
    if not images:
        raise RuntimeError("no replay images found")
    class_names = tuple(args.class_name or ["litter"])
    load_started_ns = time.perf_counter_ns()
    backend = S100PHbmBackend(
        args.model,
        class_names=class_names,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        segmentation=args.segmentation,
        letterbox_pad_value=args.letterbox_pad_value,
    )
    load_ms = (time.perf_counter_ns() - load_started_ns) / 1_000_000.0
    report = run_single_model_benchmark(
        backend,
        images,
        warmup=args.warmup,
        iterations=args.iterations,
        required_processes=args.require_process,
    )
    report["model_load_ms"] = load_ms
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "output": str(output),
        "iterations": report["iterations"],
        "fps": report["measured_loop_fps"],
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
