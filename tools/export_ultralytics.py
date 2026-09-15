from __future__ import annotations

import argparse


def parse_image_size(values: list[int]) -> int | tuple[int, int]:
    if len(values) not in {1, 2}:
        raise ValueError("image-size requires one square side or HEIGHT WIDTH")
    if any(value <= 0 or value % 32 for value in values):
        raise ValueError("image-size dimensions must be positive multiples of 32")
    return values[0] if len(values) == 1 else (values[0], values[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained Ultralytics model for fixed-shape BPU conversion")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image-size", type=int, nargs="+", default=[640])
    parser.add_argument("--opset", type=int, default=11)
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Install training extras first: pip install -e .[train]") from error
    image_size = parse_image_size(args.image_size)
    exported = YOLO(args.model).export(
        format="onnx", imgsz=image_size, opset=args.opset,
        dynamic=False, simplify=True, batch=1,
    )
    print(exported)


if __name__ == "__main__":
    main()
