#!/usr/bin/env python3
"""Bounded CPU-only ONNX compatibility benchmark for an RDK replay image.

This tool deliberately does not claim BPU/HBM performance and does not publish
events or contact any cleaner-ai / lower-controller socket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.size <= 0 or args.warmup < 0 or not 1 <= args.iterations <= 100:
        raise ValueError("invalid bounded benchmark parameters")

    import cv2
    import numpy as np

    cv2.setNumThreads(args.threads)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {args.image}")
    net = cv2.dnn.readNetFromONNX(str(args.model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    resized = cv2.resize(image, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(
        resized, scalefactor=1.0 / 255.0, size=(args.size, args.size),
        mean=(0.0, 0.0, 0.0), swapRB=True, crop=False,
    )
    output_names = net.getUnconnectedOutLayersNames()
    if not output_names:
        raise RuntimeError("ONNX network exposes no unconnected output layers")
    for _ in range(args.warmup):
        net.setInput(blob)
        net.forward(output_names)

    latencies_ms: list[float] = []
    outputs = None
    for _ in range(args.iterations):
        net.setInput(blob)
        start = time.perf_counter()
        outputs = net.forward(output_names)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    if outputs is None:
        raise RuntimeError("runtime outputs are absent")
    if isinstance(outputs, np.ndarray):
        outputs = [outputs]
    if len(outputs) != len(output_names):
        raise RuntimeError("runtime output count does not match named outputs")
    for name, output in zip(output_names, outputs, strict=True):
        if output is None or not np.isfinite(output).all():
            raise RuntimeError(f"runtime output {name!r} is absent or non-finite")
    ordered = sorted(latencies_ms)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    report = {
        "schema": "cleaner.vision-opencv-onnx-cpu-baseline/1.0",
        "claim_scope": "ARM64 CPU compatibility baseline only; not BPU/HBM evidence",
        "motion_authorized": False,
        "model": {"path": str(args.model), "bytes": args.model.stat().st_size, "sha256": _sha256(args.model)},
        "image": {"path": str(args.image), "bytes": args.image.stat().st_size, "sha256": _sha256(args.image), "shape_hwc": list(image.shape)},
        "input_shape_nchw": list(blob.shape),
        "outputs": [
            {
                "name": name,
                "shape": list(output.shape),
                "dtype": str(output.dtype),
                "minimum": float(output.min()),
                "maximum": float(output.max()),
            }
            for name, output in zip(output_names, outputs, strict=True)
        ],
        "warmup": args.warmup,
        "iterations": args.iterations,
        "opencv_threads": args.threads,
        "latency_ms": {
            "samples": latencies_ms,
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95_nearest_rank": ordered[p95_index],
            "minimum": ordered[0],
            "maximum": ordered[-1],
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
