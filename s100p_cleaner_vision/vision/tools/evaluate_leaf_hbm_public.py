#!/usr/bin/env python3
"""Evaluate leaf HBM on a hash-bound public validation/holdout package."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from cleaner_vision.vendor_runtime.detectors import S100PHbmLeafCoverageDetector


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(counts: np.ndarray) -> dict[str, object]:
    tp, fp, fn, tn = (int(value) for value in counts)
    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def confusion(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    return np.asarray([tp, fp, fn, prediction.size - tp - fp - fn], dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument(
        "--validation-threshold-scan",
        action="store_true",
        help="Select a diagnostic threshold on validation only, then apply it to holdout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest_path = args.package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "cleaner.vision-leaf-hbm-public-eval-package/1.0":
        raise ValueError("unexpected public evaluation manifest schema")
    detector = S100PHbmLeafCoverageDetector(
        str(args.model), confidence=args.threshold
    )
    leaf_id = int(manifest["leaf_id"])
    totals = {name: np.zeros(4, dtype=np.int64) for name in ("validation", "holdout")}
    scan_thresholds = [round(value / 100.0, 2) for value in range(1, 100)]
    scan_totals = {
        name: {threshold: np.zeros(4, dtype=np.int64) for threshold in scan_thresholds}
        for name in totals
    }
    latencies: list[float] = []
    rows: list[dict[str, object]] = []
    seen_hashes: set[str] = set()
    for row in manifest["rows"]:
        section = str(row["section"])
        if section not in totals:
            raise ValueError(f"unexpected section {section}")
        image = args.package / row["image"]
        mask = args.package / row["mask"]
        if sha256(image) != row["image_sha256"] or sha256(mask) != row["mask_sha256"]:
            raise ValueError(f"package hash mismatch for {image}")
        if row["image_sha256"] in seen_hashes:
            raise ValueError("evaluation image hash is duplicated")
        seen_hashes.add(row["image_sha256"])
        truth_raw = cv2.imread(str(mask), cv2.IMREAD_UNCHANGED)
        if truth_raw is None or truth_raw.ndim != 2:
            raise ValueError(f"mask is not a single-channel semantic label image: {mask}")
        truth = truth_raw == leaf_id
        started = time.perf_counter_ns()
        probability = detector.predict_probability(str(image))
        latency = (time.perf_counter_ns() - started) / 1_000_000.0
        if probability.shape != truth.shape:
            raise ValueError(f"prediction/truth shape mismatch for {image}")
        counts = confusion(probability >= args.threshold, truth)
        totals[section] += counts
        if args.validation_threshold_scan:
            for threshold in scan_thresholds:
                scan_totals[section][threshold] += confusion(
                    probability >= threshold, truth
                )
        latencies.append(latency)
        rows.append(
            {
                "section": section,
                "index": int(row["index"]),
                "sequence": row["sequence"],
                "positive": bool(row["positive"]),
                "image_sha256": row["image_sha256"],
                "latency_ms": latency,
                **metrics(counts),
            }
        )
    observed_sections = {
        section: sum(row["section"] == section for row in rows) for section in totals
    }
    if observed_sections != manifest["sections"]:
        raise ValueError("observed public evaluation section counts changed")
    diagnostic = None
    if args.validation_threshold_scan:
        validation_rows = [
            {"threshold": threshold, **metrics(scan_totals["validation"][threshold])}
            for threshold in scan_thresholds
        ]
        selected = max(
            validation_rows,
            key=lambda row: (row["f1"], row["recall"], -row["threshold"]),
        )
        selected_threshold = float(selected["threshold"])
        diagnostic = {
            "selection_partition": "validation",
            "selection_rule": "maximum micro F1, then recall, then lower threshold",
            "threshold_scan": validation_rows,
            "selected_validation": selected,
            "holdout_once_at_selected_threshold": {
                "threshold": selected_threshold,
                **metrics(scan_totals["holdout"][selected_threshold]),
            },
            "target_vehicle_or_production_threshold_authorized": False,
        }
    report = {
        "schema": "cleaner.vision-leaf-hbm-public-evaluation/1.0",
        "claim_scope": "public validation and sequence holdout INT8 evidence; not target-vehicle evidence",
        "model": str(args.model),
        "model_sha256": sha256(args.model),
        "package_manifest_sha256": sha256(manifest_path),
        "threshold": args.threshold,
        "runtime_contract": detector.runtime_contract(),
        "sections": {
            section: {"image_count": observed_sections[section], **metrics(totals[section])}
            for section in totals
        },
        "validation_selected_threshold_diagnostic": diagnostic,
        "latency_ms": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "minimum": min(latencies),
            "maximum": max(latencies),
            "scope": "decode + direct resize + NV12 conversion + HBM + softmax + original-size resize",
        },
        "rows": rows,
        "target_vehicle_accuracy_qualified": False,
        "production_activated": False,
        "motion_authorized": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("schema", "model_sha256", "sections", "latency_ms")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
