from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from PIL import Image

from .backends.ultralytics_backend import UltralyticsBackend
from .pipeline import VisionPipeline


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def iter_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(source)
    return sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded offline image-sequence replay")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True, help="JSONL event output")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--fps", type=float, default=10.0, help="Synthetic monotonic capture cadence")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.fps <= 0.0:
        raise ValueError("fps must be positive")
    images = iter_images(Path(args.source).resolve())
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise ValueError("no replay images found")

    backend = UltralyticsBackend(args.model, confidence=args.confidence, image_size=args.image_size)
    class_table = {int(key): str(value) for key, value in backend._model.names.items()}
    pipeline = VisionPipeline(backend, allowed_classes=class_table)
    cadence_ns = int(1_000_000_000 / args.fps)
    # Keep every synthetic capture timestamp in the past. Processing can be
    # faster than the requested cadence on a workstation; future capture
    # timestamps would violate the protocol's publish >= capture invariant.
    start_ns = time.monotonic_ns() - (len(images) - 1) * cadence_ns
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    event_count = detection_count = 0
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for frame_seq, path in enumerate(images):
            with Image.open(path) as image:
                width, height = image.size
            event = pipeline.process(
                str(path),
                image_width=width,
                image_height=height,
                frame_seq=frame_seq,
                capture_monotonic_ns=start_ns + frame_seq * cadence_ns,
            )
            stream.write(event.to_json(class_table) + "\n")
            event_count += 1
            detection_count += len(event.detections)
    print(json.dumps({
        "schema": "cleaner.vision-replay-report/1.0",
        "source": str(Path(args.source).resolve()),
        "output": str(output),
        "frames": event_count,
        "detections": detection_count,
        "capture_clock": "synthetic_monotonic_cadence",
        "position_policy": "invalid_until_calibrated",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
