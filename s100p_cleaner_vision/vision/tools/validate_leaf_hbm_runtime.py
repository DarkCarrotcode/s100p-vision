#!/usr/bin/env python3
"""Inspect a semantic leaf HBM on real S100P runtime without enabling motion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np

from cleaner_vision.vendor_runtime.detectors import S100PHbmLeafCoverageDetector


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--minimum-component-area-px", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    if any(not image.is_file() for image in args.image):
        raise FileNotFoundError("one or more image paths do not exist")
    detector = S100PHbmLeafCoverageDetector(
        str(args.model),
        confidence=args.confidence,
        minimum_component_area_px=args.minimum_component_area_px,
    )
    rows: list[dict[str, object]] = []
    all_latencies: list[float] = []
    for image in args.image:
        latencies: list[float] = []
        probability: np.ndarray | None = None
        for _ in range(args.repeats):
            started = time.perf_counter_ns()
            probability = detector.predict_probability(str(image))
            latencies.append((time.perf_counter_ns() - started) / 1_000_000.0)
        assert probability is not None
        detections = detector.detections_from_probability(probability)
        all_latencies.extend(latencies)
        rows.append(
            {
                "image": str(image),
                "image_sha256": sha256(image),
                "probability_shape_hw": list(probability.shape),
                "probability_min": float(probability.min()),
                "probability_max": float(probability.max()),
                "probability_mean": float(probability.mean()),
                "threshold_positive_pixels": int(
                    np.count_nonzero(probability >= args.confidence)
                ),
                "component_detections": len(detections),
                "latency_ms": latencies,
            }
        )
    report = {
        "schema": "cleaner.vision-leaf-hbm-runtime-smoke/1.0",
        "claim_scope": "S100P runtime interface and latency smoke; not accuracy evidence",
        "model": str(args.model),
        "model_bytes": args.model.stat().st_size,
        "model_sha256": sha256(args.model),
        "confidence": args.confidence,
        "minimum_component_area_px": args.minimum_component_area_px,
        "runtime_contract": detector.runtime_contract(),
        "images": len(rows),
        "repeats_per_image": args.repeats,
        "latency_ms": {
            "mean": statistics.fmean(all_latencies),
            "median": statistics.median(all_latencies),
            "minimum": min(all_latencies),
            "maximum": max(all_latencies),
            "scope": "image decode + resize + NV12 conversion + HBM + softmax + output resize",
        },
        "rows": rows,
        "target_vehicle_accuracy_qualified": False,
        "production_activated": False,
        "motion_authorized": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
