from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare one shared model with a sequential model bundle on identical images")
    parser.add_argument("--shared", required=True)
    parser.add_argument("--bundle", action="append", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.03)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("PyTorch and Ultralytics are required") from error
    images = sorted(
        path for path in Path(args.images).resolve().rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit("no benchmark images found")
    candidates = {
        "shared": [YOLO(args.shared)],
        "sequential_bundle": [YOLO(path) for path in args.bundle],
    }
    report = {
        "schema": "sanitation-model-bundle-benchmark/1",
        "images": str(Path(args.images).resolve()), "unique_images": len(images),
        "image_size": args.image_size, "iterations": args.iterations, "results": {},
        "scope": "PyTorch workstation latency on identical images; not an S100P BPU or Qwen-concurrency result.",
    }
    sequence = [images[index % len(images)] for index in range(args.warmup + args.iterations)]
    for name, models in candidates.items():
        for image in sequence[: args.warmup]:
            for model in models:
                model.predict(str(image), imgsz=args.image_size, conf=args.confidence, device=args.device, verbose=False)
        if torch.cuda.is_available() and args.device != "cpu":
            torch.cuda.synchronize()
        latencies = []
        for image in sequence[args.warmup:]:
            started = time.perf_counter()
            for model in models:
                model.predict(str(image), imgsz=args.image_size, conf=args.confidence, device=args.device, verbose=False)
            if torch.cuda.is_available() and args.device != "cpu":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000.0)
        mean = statistics.fmean(latencies)
        report["results"][name] = {
            "models": [str(Path(model.ckpt_path).resolve()) for model in models],
            "model_count": len(models), "mean_ms": mean,
            "median_ms": statistics.median(latencies), "p95_ms": _percentile(latencies, 0.95),
            "p99_ms": _percentile(latencies, 0.99), "fps_from_mean": 1000.0 / mean,
        }
    shared = report["results"]["shared"]["mean_ms"]
    bundle = report["results"]["sequential_bundle"]["mean_ms"]
    report["shared_speedup_vs_bundle"] = bundle / shared
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
