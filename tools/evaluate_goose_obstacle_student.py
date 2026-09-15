from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw

from tools.evaluate_goose_leaf_student import matching_pairs, polygons_to_mask
from tools.evaluate_goose_leaf_teacher import binary_counts, metrics
from tools.prepare_goose_obstacle_yolo import DYNAMIC_OBSTACLE_IDS, STATIC_OBSTACLE_IDS


def truth_masks(label_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if label_ids.ndim != 2:
        raise ValueError("GOOSE label-id mask must be two-dimensional")
    return (
        np.isin(label_ids, tuple(STATIC_OBSTACLE_IDS)),
        np.isin(label_ids, tuple(DYNAMIC_OBSTACLE_IDS)),
    )


def metric_payload(counts: np.ndarray) -> dict:
    tp, fp, fn, tn = (int(value) for value in counts)
    return {"counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, **metrics(tp, fp, fn)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate static/dynamic YOLO obstacle masks on GOOSE labels")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument(
        "--max-det", type=int, default=2000,
        help="Raise Ultralytics' 300-instance default for dense semantic components",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-examples", type=int, default=12)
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
    totals = [np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)]
    combined_total = np.zeros(4, dtype=np.int64)
    latencies_ms = []
    per_image = []

    for index, (image_path, mask_path) in enumerate(pairs):
        label_ids = np.asarray(Image.open(mask_path))
        truths = truth_masks(label_ids)
        height, width = label_ids.shape
        started = time.perf_counter()
        result = model.predict(
            str(image_path), imgsz=args.image_size, conf=args.confidence,
            iou=args.iou, max_det=args.max_det, device=args.device,
            retina_masks=True, verbose=False,
        )[0]
        if torch.cuda.is_available() and args.device != "cpu":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        polygons_by_class: list[list[np.ndarray]] = [[], []]
        if result.masks is not None and result.boxes is not None:
            for polygon, class_tensor in zip(result.masks.xy, result.boxes.cls):
                class_id = int(class_tensor.item())
                if 0 <= class_id < 2:
                    polygons_by_class[class_id].append(np.asarray(polygon))
        predictions = tuple(
            polygons_to_mask(polygons, width, height) for polygons in polygons_by_class
        )
        row = {"image": str(image_path), "classes": {}}
        for class_id, name in enumerate(("static_obstacle", "dynamic_obstacle")):
            counts = np.asarray(binary_counts(truths[class_id], predictions[class_id]), dtype=np.int64)
            totals[class_id] += counts
            row["classes"][name] = metric_payload(counts)
        combined_truth = truths[0] | truths[1]
        combined_prediction = predictions[0] | predictions[1]
        combined_counts = np.asarray(binary_counts(combined_truth, combined_prediction), dtype=np.int64)
        combined_total += combined_counts
        row["combined"] = metric_payload(combined_counts)
        per_image.append(row)

        if index < args.save_examples:
            rgb = np.asarray(Image.open(image_path).convert("RGB")).copy()
            # Dim the scene, then show truth as thin-looking blends and prediction
            # agreement/error with distinct colors.
            rgb = (rgb * 0.65).astype(np.uint8)
            static_tp = truths[0] & predictions[0]
            dynamic_tp = truths[1] & predictions[1]
            false_positive = (~combined_truth) & combined_prediction
            false_negative = combined_truth & (~combined_prediction)
            rgb[static_tp] = (225, 70, 45)
            rgb[dynamic_tp] = (50, 130, 245)
            rgb[false_positive] = (245, 210, 35)
            rgb[false_negative] = (220, 45, 210)
            rendered = Image.fromarray(rgb)
            draw = ImageDraw.Draw(rendered)
            draw.rectangle((0, 0, min(width, 900), 30), fill=(255, 255, 255))
            draw.text(
                (6, 8), "static TP=red dynamic TP=blue FP=yellow FN=magenta", fill=(0, 0, 0)
            )
            rendered.save(example_output / f"{index:03d}_{image_path.stem}.jpg", quality=90)

    sequence_counts: dict[str, int] = {}
    for image_path, _ in pairs:
        sequence_counts[image_path.parent.name] = sequence_counts.get(image_path.parent.name, 0) + 1
    report = {
        "model": str(Path(args.model).resolve()),
        "dataset_roots": [str(root) for root in roots],
        "image_count": len(pairs),
        "sequence_count": len(sequence_counts),
        "sequence_image_counts": sequence_counts,
        "confidence": args.confidence,
        "nms_iou": args.iou,
        "max_detections": args.max_det,
        "image_size": args.image_size,
        "classes": {
            "static_obstacle": metric_payload(totals[0]),
            "dynamic_obstacle": metric_payload(totals[1]),
        },
        "combined_obstacle": metric_payload(combined_total),
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[round(0.95 * (len(latencies_ms) - 1))],
        },
        "scope_warning": (
            "GOOSE public validation with train sequences excluded by name. This remains an "
            "off-road camera domain, not a target-sweeper safety or collision-avoidance result."
        ),
        "per_image": per_image,
    }
    (output / "obstacle_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
