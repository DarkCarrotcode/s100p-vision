#!/usr/bin/env python3
"""Create deterministic float32 calibration tensors for a split-head YOLO11 model.

The output intentionally follows the OpenExplorer YOLO sample convention:
one ``*.rgb.npy`` file per image containing RGB, NCHW, float32 values in [0, 1].
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def letterbox(image: np.ndarray, size: int, pad_value: int = 114) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    left = (size - resized_width) // 2
    right = size - resized_width - left
    top = (size - resized_height) // 2
    bottom = size - resized_height - top
    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--pad-value", type=int, default=114)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.pad_value <= 255:
        raise ValueError("pad-value must be in [0, 255]")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images = sorted(
        path
        for path in args.source_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise RuntimeError(f"no calibration images in {args.source_dir}")

    rows: list[dict[str, object]] = []
    for index, path in enumerate(images):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot decode calibration image: {path}")
        padded = letterbox(bgr, args.size, args.pad_value)
        rgb_chw = np.ascontiguousarray(
            padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32
        )
        rgb_chw *= np.float32(1.0 / 255.0)
        output = args.output_dir / f"{index:03d}_{path.stem}.rgb.npy"
        np.save(output, rgb_chw)
        rows.append(
            {
                "source": path.name,
                "source_sha256": sha256(path),
                "source_shape_hwc": list(bgr.shape),
                "tensor": output.name,
                "tensor_sha256": sha256(output),
                "tensor_shape_chw": list(rgb_chw.shape),
                "tensor_dtype": str(rgb_chw.dtype),
                "tensor_min": float(rgb_chw.min()),
                "tensor_max": float(rgb_chw.max()),
            }
        )

    report = {
        "schema": "cleaner.vision-oe-calibration/1.0",
        "claim_scope": "HBM quantization calibration input; not accuracy evidence",
        "preprocess": {
            "resize": "ultralytics-compatible aspect-preserving letterbox",
            "pad_value_bgr": [args.pad_value, args.pad_value, args.pad_value],
            "channel_order": "RGB",
            "layout": "CHW",
            "dtype": "float32",
            "scale": 1.0 / 255.0,
            "size": args.size,
        },
        "count": len(rows),
        "rows": rows,
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"calibration_count={len(rows)}")
    print(f"report={args.report}")


if __name__ == "__main__":
    main()
