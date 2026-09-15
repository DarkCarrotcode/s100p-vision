from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image

from sanitation_vision.detectors import OnnxLeafCoverageDetector


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion(prediction: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, int]:
    if prediction.shape != truth.shape:
        raise ValueError("prediction and truth shapes differ")
    prediction = prediction.astype(bool, copy=False)
    truth = truth.astype(bool, copy=False)
    return (
        int(np.count_nonzero(prediction & truth)),
        int(np.count_nonzero(prediction & ~truth)),
        int(np.count_nonzero(~prediction & truth)),
        int(np.count_nonzero(~prediction & ~truth)),
    )


def metrics(counts: tuple[int, int, int, int]) -> dict:
    tp, fp, fn, tn = counts
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "f1": f1,
    }


def add_counts(left: tuple[int, int, int, int], right: tuple[int, int, int, int]):
    return tuple(a + b for a, b in zip(left, right))


def platform_for_sequence(sequence: str) -> str:
    platform = sequence.split("_", 1)[0].lower()
    if platform not in {"alice", "spot"}:
        raise ValueError(f"unsupported GOOSE-Ex platform prefix: {sequence}")
    return platform


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen semantic ONNX on the external GOOSE/GOOSE-Ex Vegetation/'leaves' source class"
    )
    parser.add_argument("--subset-report", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--onnx-verification", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--visualizations", type=int, default=8)
    args = parser.parse_args()
    if args.visualizations < 0:
        raise ValueError("visualizations must be non-negative")

    subset_path = Path(args.subset_report).resolve()
    subset_root = subset_path.parent
    model_path = Path(args.model).resolve()
    verification_path = Path(args.onnx_verification).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite external evaluation: {output}")
    output.mkdir(parents=True)

    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("passed") is not True:
        raise ValueError("ONNX verification report is not passed")
    model_sha256 = sha256_file(model_path)
    if model_sha256 != verification.get("onnx_sha256"):
        raise ValueError("model SHA-256 differs from ONNX verification report")
    threshold = float(verification["frozen_leaf_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("frozen threshold is invalid")
    records = subset.get("records")
    if not isinstance(records, list) or len(records) != int(subset["selected_count"]):
        raise ValueError("subset records do not match selected_count")
    keys = [(str(row["sequence"]), str(row["stem"])) for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError("subset contains duplicate sequence/stem records")

    detector = OnnxLeafCoverageDetector(str(model_path), confidence=threshold)
    group_counts: dict[str, tuple[int, int, int, int]] = {
        "overall": (0, 0, 0, 0),
        "positive_frames": (0, 0, 0, 0),
        "negative_frames": (0, 0, 0, 0),
    }
    group_images: dict[str, int] = {name: 0 for name in group_counts}
    rows = []
    latencies = []
    positive_indices = [index for index, row in enumerate(records) if row["kind"] == "positive"]
    if args.visualizations and positive_indices:
        positions = np.linspace(
            0, len(positive_indices) - 1, min(args.visualizations, len(positive_indices)), dtype=int
        )
        visualized = {positive_indices[int(position)] for position in positions}
    else:
        visualized = set()
    examples = output / "examples"

    for index, row in enumerate(records):
        sequence = str(row["sequence"])
        stem = str(row["stem"])
        kind = str(row["kind"])
        if kind not in {"positive", "negative"}:
            raise ValueError(f"invalid record kind: {kind}")
        image_path = (subset_root / "images" / sequence / f"{stem}.png").resolve()
        mask_path = (subset_root / "labels" / sequence / f"{stem}.png").resolve()
        if subset_root not in image_path.parents or subset_root not in mask_path.parents:
            raise ValueError("derived subset path escapes its root")
        if image_path.stat().st_size != int(row["image_bytes"]):
            raise ValueError(f"image size differs from subset report: {image_path}")
        if mask_path.stat().st_size != int(row["mask_bytes"]):
            raise ValueError(f"mask size differs from subset report: {mask_path}")
        with Image.open(mask_path) as handle:
            truth = np.asarray(handle) == int(subset["leaf_label_id"])
        started = time.perf_counter()
        probability = detector.predict_probability(str(image_path))
        latencies.append((time.perf_counter() - started) * 1000.0)
        if probability.shape != truth.shape or not np.all(np.isfinite(probability)):
            raise ValueError(f"invalid probability output for {image_path}")
        prediction = probability >= threshold
        item_counts = confusion(prediction, truth)
        platform = platform_for_sequence(sequence)
        groups = ("overall", f"{kind}_frames", f"platform:{platform}", f"sequence:{sequence}")
        for group in groups:
            group_counts[group] = add_counts(group_counts.get(group, (0, 0, 0, 0)), item_counts)
            group_images[group] = group_images.get(group, 0) + 1
        rows.append(
            {
                "sequence": sequence,
                "platform": platform,
                "stem": stem,
                "kind": kind,
                "leaf_pixels_in_subset_report": int(row["leaf_pixels"]),
                "image_sha256": sha256_file(image_path),
                "mask_sha256": sha256_file(mask_path),
                "shape_hw": list(truth.shape),
                **metrics(item_counts),
            }
        )
        if index in visualized:
            examples.mkdir(exist_ok=True)
            with Image.open(image_path) as handle:
                rgb = np.asarray(handle.convert("RGB"))
            overlay = rgb.copy()
            overlay[prediction] = (255, 80, 30)
            overlay[truth] = np.maximum(
                overlay[truth], np.asarray([30, 220, 70], dtype=np.uint8)
            )
            Image.fromarray((0.55 * rgb + 0.45 * overlay).astype(np.uint8)).save(
                examples / f"{index:03d}_{sequence}.jpg"
            )

    ordered_groups = {}
    for group in sorted(group_counts):
        ordered_groups[group] = {
            "images": group_images[group],
            **metrics(group_counts[group]),
        }
    report = {
        "schema": "goose-leaf-external-evaluation/1",
        "evidence_scope": "public_cross_platform_external_validation",
        "selection_policy": "The model and pixel threshold were frozen before this dataset was downloaded; no threshold scan or training uses these images.",
        "subset_report": str(subset_path),
        "subset_report_sha256": sha256_file(subset_path),
        "source_url": subset["source_url"],
        "license": subset["license"],
        "model": str(model_path),
        "model_sha256": model_sha256,
        "onnx_verification": str(verification_path),
        "onnx_verification_sha256": sha256_file(verification_path),
        "frozen_leaf_threshold": threshold,
        "images": len(rows),
        "positive_images": sum(row["kind"] == "positive" for row in rows),
        "negative_images": sum(row["kind"] == "negative" for row in rows),
        "groups": ordered_groups,
        "host_latency_ms": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "p95": float(np.percentile(latencies, 95)),
            "maximum": max(latencies),
            "scope": "ONNX Runtime CPU including image decode, resize, inference and probability resize; not S100P",
        },
        "rows": rows,
        "limitations": [
            "GOOSE-Ex is external public off-road imagery from Alice and Spot, not target-sweeper imagery.",
            "This evaluates only the leaf semantic head; litter, obstacles, mapping and vehicle safety have separate gates.",
            "The small, naturally imbalanced subset cannot establish a production recall guarantee.",
        ],
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"rows"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
