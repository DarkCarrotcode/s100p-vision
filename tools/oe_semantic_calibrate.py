#!/usr/bin/env python3
"""Create deterministic direct-resize calibration tensors for semantic models.

The output follows the OpenExplorer training-input convention: one RGB CHW
float32 ``*.rgb.npy`` tensor in [0, 1] per image.  Unlike the YOLO helper, this
tool deliberately does not letterbox because the leaf LR-ASPP graph was trained
and exported with a direct 640x384 resize.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def direct_resize_rgb_chw(
    bgr: np.ndarray, *, width: int, height: int
) -> np.ndarray:
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("calibration image must be BGR HWC with three channels")
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError("semantic NV12 width and height must be positive even values")
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    tensor = np.ascontiguousarray(
        resized[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32
    )
    tensor *= np.float32(1.0 / 255.0)
    return tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2:
        raise ValueError("width and height must be positive even values for NV12")
    if not args.source_dir.is_dir():
        raise FileNotFoundError(args.source_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images = sorted(
        path
        for path in args.source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise RuntimeError(f"no calibration images in {args.source_dir}")

    rows: list[dict[str, object]] = []
    for index, path in enumerate(images):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot decode calibration image: {path}")
        tensor = direct_resize_rgb_chw(
            bgr, width=args.width, height=args.height
        )
        output = args.output_dir / f"{index:03d}_{path.stem}.rgb.npy"
        np.save(output, tensor)
        rows.append(
            {
                "source": path.name,
                "source_sha256": sha256(path),
                "source_shape_hwc": list(bgr.shape),
                "tensor": output.name,
                "tensor_sha256": sha256(output),
                "tensor_shape_chw": list(tensor.shape),
                "tensor_dtype": str(tensor.dtype),
                "tensor_min": float(tensor.min()),
                "tensor_max": float(tensor.max()),
            }
        )

    report = {
        "schema": "cleaner.vision-oe-semantic-calibration/1.0",
        "claim_scope": "HBM PTQ calibration input; not accuracy evidence",
        "preprocess": {
            "resize": "direct_bilinear",
            "target_size_wh": [args.width, args.height],
            "channel_order": "RGB",
            "layout": "CHW",
            "dtype": "float32",
            "scale": 1.0 / 255.0,
            "graph_normalization": "ImageNet mean/std embedded in ONNX",
        },
        "count": len(rows),
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"calibration_count={len(rows)}")
    print(f"report={args.report}")


if __name__ == "__main__":
    main()
