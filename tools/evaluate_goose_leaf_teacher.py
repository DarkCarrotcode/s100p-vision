from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw


def binary_counts(truth: np.ndarray, prediction: np.ndarray) -> tuple[int, int, int, int]:
    if truth.shape != prediction.shape:
        raise ValueError("truth and prediction shapes differ")
    truth = truth.astype(bool)
    prediction = prediction.astype(bool)
    tp = int(np.count_nonzero(truth & prediction))
    fp = int(np.count_nonzero(~truth & prediction))
    fn = int(np.count_nonzero(truth & ~prediction))
    tn = int(np.count_nonzero(~truth & ~prediction))
    return tp, fp, fn, tn


def metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "iou": iou, "f1": f1}


def center_square(image: Image.Image) -> Image.Image:
    side = min(image.width, image.height)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def evaluation_context(split: str) -> tuple[str, str]:
    if split == "validation":
        return (
            "GOOSE public validation leaf-positive subset",
            "The images are from the official validation split and are independent of the public "
            "teacher training split. The subset is small, sequence-correlated, and deliberately "
            "filtered to leaf-positive frames, so it is not a dataset-wide or target-vehicle claim.",
        )
    return (
        "GOOSE public train leaf-positive subset",
        "This subset is sequence-correlated and belongs to the teacher's public training split. "
        "Metrics validate preprocessing/output semantics only and are not a generalization claim.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the GOOSE PP-LiteSeg teacher on a leaf-mask subset")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--leaf-id", type=int, default=5)
    parser.add_argument("--input-size", type=int, default=768)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-examples", type=int, default=12)
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="train",
        help="Official GOOSE source split; controls the report's validity warning",
    )
    args = parser.parse_args()

    try:
        import torch
    except ImportError as error:
        raise SystemExit("PyTorch is required") from error

    root = Path(args.dataset_root).resolve()
    output = Path(args.output).resolve()
    example_output = output / "examples"
    output.mkdir(parents=True, exist_ok=True)
    example_output.mkdir(parents=True, exist_ok=True)
    pairs = []
    for image_path in sorted((root / "images").rglob("*.png")):
        relative = image_path.relative_to(root / "images")
        mask_path = root / "labels" / relative
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    if not pairs:
        raise SystemExit("No matching image/mask pairs found")

    model = torch.jit.load(str(Path(args.model).resolve()), map_location=args.device).eval()
    totals = np.zeros(4, dtype=np.int64)
    latencies_ms = []
    per_image = []
    with torch.inference_mode():
        for index, (image_path, mask_path) in enumerate(pairs):
            original = Image.open(image_path).convert("RGB")
            image = center_square(original).resize(
                (args.input_size, args.input_size), Image.Resampling.BILINEAR
            )
            mask = center_square(Image.open(mask_path)).resize(
                (args.input_size, args.input_size), Image.Resampling.NEAREST
            )
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(args.device)
            started = time.perf_counter()
            logits = model(tensor)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            prediction_ids = logits.argmax(dim=1)[0].cpu().numpy()
            truth_ids = np.asarray(mask)
            truth = truth_ids == args.leaf_id
            prediction = prediction_ids == args.leaf_id
            counts = binary_counts(truth, prediction)
            totals += np.asarray(counts, dtype=np.int64)
            row = {
                "image": str(image_path),
                "truth_leaf_pixels": int(truth.sum()),
                "predicted_leaf_pixels": int(prediction.sum()),
                "tp": counts[0], "fp": counts[1], "fn": counts[2], "tn": counts[3],
                **metrics(counts[0], counts[1], counts[2]),
            }
            per_image.append(row)
            if index < args.save_examples:
                overlay = np.asarray(image).copy()
                tp_mask = truth & prediction
                fp_mask = ~truth & prediction
                fn_mask = truth & ~prediction
                overlay[tp_mask] = (0.35 * overlay[tp_mask] + 0.65 * np.asarray([20, 220, 70])).astype(np.uint8)
                overlay[fp_mask] = (0.35 * overlay[fp_mask] + 0.65 * np.asarray([40, 120, 250])).astype(np.uint8)
                overlay[fn_mask] = (0.35 * overlay[fn_mask] + 0.65 * np.asarray([240, 55, 55])).astype(np.uint8)
                rendered = Image.fromarray(overlay)
                draw = ImageDraw.Draw(rendered)
                draw.rectangle((0, 0, args.input_size, 28), fill=(255, 255, 255))
                draw.text((6, 7), "green=TP blue=FP red=FN", fill=(0, 0, 0))
                rendered.save(example_output / f"{index:03d}_{image_path.stem}.jpg", quality=92)

    tp, fp, fn, tn = (int(value) for value in totals)
    split_label, warning = evaluation_context(args.split)
    sequence_counts: dict[str, int] = {}
    for image_path, _ in pairs:
        sequence = image_path.parent.name
        sequence_counts[sequence] = sequence_counts.get(sequence, 0) + 1
    report = {
        "model": str(Path(args.model).resolve()),
        "dataset_root": str(root),
        "split": split_label,
        "image_count": len(pairs),
        "sequence_count": len(sequence_counts),
        "sequence_image_counts": sequence_counts,
        "leaf_label_id": args.leaf_id,
        "input_size": args.input_size,
        "device": args.device,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "micro": metrics(tp, fp, fn),
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": sorted(latencies_ms)[round(0.95 * (len(latencies_ms) - 1))],
        },
        "warning": warning,
        "per_image": per_image,
    }
    (output / "teacher_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
