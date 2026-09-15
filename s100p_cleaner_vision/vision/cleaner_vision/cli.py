from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from PIL import Image

from .backends.ultralytics_backend import UltralyticsBackend
from .pipeline import VisionPipeline


def _image(args: argparse.Namespace) -> None:
    path = Path(args.image).resolve()
    with Image.open(path) as image:
        width, height = image.size
    backend = UltralyticsBackend(
        args.model,
        confidence=args.confidence,
        image_size=args.image_size,
    )
    class_table = {int(key): str(value) for key, value in backend._model.names.items()}
    pipeline = VisionPipeline(backend, allowed_classes=class_table)
    capture_ns = time.monotonic_ns()
    event = pipeline.process(
        str(path),
        image_width=width,
        image_height=height,
        frame_seq=0,
        capture_monotonic_ns=capture_ns,
    )
    text = json.dumps(event.to_dict(class_table), ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(prog="cleaner-vision")
    subcommands = parser.add_subparsers(dest="command", required=True)
    image = subcommands.add_parser("image", help="Run one PC/offline image through Ultralytics")
    image.add_argument("--model", required=True)
    image.add_argument("--image", required=True)
    image.add_argument("--output")
    image.add_argument("--confidence", type=float, default=0.25)
    image.add_argument("--image-size", type=int, default=640)
    image.set_defaults(handler=_image)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

