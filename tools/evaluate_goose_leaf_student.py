from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tools.evaluate_goose_leaf_teacher import binary_counts, metrics


def matching_pairs(roots: list[Path]) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for root in roots:
        for image_path in sorted((root / "images").rglob("*.png")):
            mask_path = root / "labels" / image_path.relative_to(root / "images")
            if mask_path.is_file():
                pairs.append((image_path, mask_path))
    return pairs


def polygons_to_mask(polygons, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    contours = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            continue
        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        contours.append(points.astype(np.int32))
    if contours:
        cv2.fillPoly(mask, contours, color=1)
    return mask.astype(bool)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO leaf segmenter against GOOSE semantic masks")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--leaf-id", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-examples", type=int, default=16)
    args = parser.parse_args()

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("PyTorch and Ultralytics are required") from error

    roots = [Path(value).resolve() for value in args.dataset_root]
    pairs = matching_pairs(roots)
    if not pairs:
        raise SystemExit("No matching image/mask pairs found")
    output = Path(args.output).resolve()
    example_output = output / "examples"
    output.mkdir(parents=True, exist_ok=True)
    example_output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    totals = np.zeros(4, dtype=np.int64)
    positive_totals = np.zeros(4, dtype=np.int64)
    negative_totals = np.zeros(4, dtype=np.int64)
    latencies_ms: list[float] = []
    per_image = []

    for index, (image_path, mask_path) in enumerate(pairs):
        truth_ids = np.asarray(Image.open(mask_path))
        truth = truth_ids == args.leaf_id
        height, width = truth.shape
        started = time.perf_counter()
        result = model.predict(
            str(image_path), imgsz=args.image_size, conf=args.confidence,
            iou=args.iou, device=args.device, retina_masks=True, verbose=False,
        )[0]
        if torch.cuda.is_available() and args.device != "cpu":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        polygons = result.masks.xy if result.masks is not None else []
        prediction = polygons_to_mask(polygons, width, height)
        counts = np.asarray(binary_counts(truth, prediction), dtype=np.int64)
        totals += counts
        is_positive = bool(truth.any())
        if is_positive:
            positive_totals += counts
        else:
            negative_totals += counts
        row = {
            "image": str(image_path),
            "positive_frame": is_positive,
            "truth_leaf_pixels": int(truth.sum()),
            "predicted_leaf_pixels": int(prediction.sum()),
            "tp": int(counts[0]), "fp": int(counts[1]),
            "fn": int(counts[2]), "tn": int(counts[3]),
            **metrics(int(counts[0]), int(counts[1]), int(counts[2])),
        }
        per_image.append(row)
        if index < args.save_examples:
            rgb = np.asarray(Image.open(image_path).convert("RGB")).copy()
            rgb[truth & prediction] = (0.35 * rgb[truth & prediction] + 0.65 * np.asarray([20, 220, 70])).astype(np.uint8)
            rgb[~truth & prediction] = (0.35 * rgb[~truth & prediction] + 0.65 * np.asarray([40, 120, 250])).astype(np.uint8)
            rgb[truth & ~prediction] = (0.35 * rgb[truth & ~prediction] + 0.65 * np.asarray([240, 55, 55])).astype(np.uint8)
            rendered = Image.fromarray(rgb)
            draw = ImageDraw.Draw(rendered)
            draw.rectangle((0, 0, min(width, 760), 30), fill=(255, 255, 255))
            draw.text((6, 8), "green=TP blue=FP red=FN", fill=(0, 0, 0))
            rendered.save(example_output / f"{index:03d}_{image_path.stem}.jpg", quality=90)

    def summarize(counts: np.ndarray) -> dict:
        tp, fp, fn, tn = (int(value) for value in counts)
        return {"counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, **metrics(tp, fp, fn)}

    sequence_counts: dict[str, int] = {}
    for image_path, _ in pairs:
        sequence_counts[image_path.parent.name] = sequence_counts.get(image_path.parent.name, 0) + 1
    report = {
        "model": str(Path(args.model).resolve()),
        "dataset_roots": [str(root) for root in roots],
        "image_count": len(pairs),
        "positive_frames": sum(item["positive_frame"] for item in per_image),
        "negative_frames": sum(not item["positive_frame"] for item in per_image),
        "sequence_count": len(sequence_counts),
        "sequence_image_counts": sequence_counts,
        "confidence": args.confidence,
        "nms_iou": args.iou,
        "image_size": args.image_size,
        "micro": summarize(totals),
        "positive_frames_micro": summarize(positive_totals),
        "negative_frames_micro": summarize(negative_totals),
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[round(0.95 * (len(latencies_ms) - 1))],
        },
        "scope_warning": (
            "This is a public GOOSE validation diagnostic and includes threshold selection risk. "
            "It is not a target-sweeper test or S100P latency result."
        ),
        "per_image": per_image,
    }
    (output / "student_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
