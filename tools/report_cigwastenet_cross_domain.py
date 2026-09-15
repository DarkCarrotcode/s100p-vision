#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

from PIL import Image

from tools.audit_yolo_detection_dataset import parse_rows, sha256


def computed_comparison_id(report: dict[str, Any]) -> str:
    payload = dict(report)
    payload.pop("comparison_id", None)
    return hashlib.sha256(json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()[:16]


def target_size_distribution(dataset_root: Path, image_size: int) -> dict[str, Any]:
    image_root = dataset_root / "images" / "test"
    label_root = dataset_root / "labels" / "test"
    maximum_dimensions = []
    widths = []
    heights = []
    for image_path in sorted(image_root.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        with Image.open(image_path) as image:
            source_width, source_height = image.size
        scale = image_size / max(source_width, source_height)
        for _, _, _, width, height in parse_rows(
            label_root / f"{image_path.stem}.txt", 1
        ):
            width_px = width * source_width * scale
            height_px = height * source_height * scale
            widths.append(width_px)
            heights.append(height_px)
            maximum_dimensions.append(max(width_px, height_px))
    if not maximum_dimensions:
        raise ValueError("cross-domain test split has no ground-truth boxes")
    bins = {
        "lt8": sum(value < 8.0 for value in maximum_dimensions),
        "8_16": sum(8.0 <= value < 16.0 for value in maximum_dimensions),
        "16_32": sum(16.0 <= value < 32.0 for value in maximum_dimensions),
        "32_96": sum(32.0 <= value < 96.0 for value in maximum_dimensions),
        "ge96": sum(value >= 96.0 for value in maximum_dimensions),
    }
    return {
        "instances": len(maximum_dimensions),
        "median_bbox_width_px_at_input": statistics.median(widths),
        "median_bbox_height_px_at_input": statistics.median(heights),
        "median_bbox_max_dimension_px_at_input": statistics.median(
            maximum_dimensions
        ),
        "max_dimension_bins_px": bins,
        "fraction_below_16_px": (bins["lt8"] + bins["8_16"])
        / len(maximum_dimensions),
        "fraction_below_32_px": (
            bins["lt8"] + bins["8_16"] + bins["16_32"]
        ) / len(maximum_dimensions),
    }


def build_comparison(
    dataset_report_path: Path,
    structural_audit_path: Path,
    semantic_alignment_path: Path,
    run_specs: list[str],
    *,
    image_size: int,
) -> dict[str, Any]:
    dataset_report_path = dataset_report_path.resolve()
    structural_audit_path = structural_audit_path.resolve()
    semantic_alignment_path = semantic_alignment_path.resolve()
    dataset_report = json.loads(dataset_report_path.read_text(encoding="utf-8"))
    structural = json.loads(structural_audit_path.read_text(encoding="utf-8"))
    semantic = json.loads(semantic_alignment_path.read_text(encoding="utf-8"))
    if dataset_report.get("schema") != "cigwastenet-litter-detection-diagnostic/1":
        raise ValueError("unsupported materialized dataset report")
    if structural.get("schema") != "sanitation-yolo-obb-dataset-audit/1":
        raise ValueError("unsupported source structural audit")
    if semantic.get("schema") != "dataset-semantic-alignment-report/1":
        raise ValueError("unsupported semantic alignment report")
    if semantic.get("qualified") is not False:
        raise ValueError("CigWasteNet diagnostic must not claim semantic qualification")
    if dataset_report["source_audit"]["sha256"] != sha256(structural_audit_path):
        raise ValueError("materialized dataset is not bound to this structural audit")
    if dataset_report["source_dataset_fingerprint_sha256"] != structural.get(
        "dataset_fingerprint_sha256"
    ):
        raise ValueError("source dataset fingerprints differ")
    dataset_root = Path(dataset_report["dataset_yaml"]["path"]).resolve().parent
    if sha256(dataset_root / "dataset.yaml") != dataset_report["dataset_yaml"]["sha256"]:
        raise ValueError("materialized dataset YAML changed after conversion")
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size < 32:
        raise ValueError("image_size must be an integer of at least 32")

    runs = []
    seen_names = set()
    for specification in run_specs:
        parts = specification.split("|", 2)
        if len(parts) != 3 or not all(parts):
            raise ValueError("--run must use name|evaluation.json|threshold.json")
        name, raw_evaluation, raw_threshold = parts
        if name in seen_names:
            raise ValueError(f"duplicate run name: {name}")
        seen_names.add(name)
        evaluation_path = Path(raw_evaluation).resolve()
        threshold_path = Path(raw_threshold).resolve()
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
        if Path(evaluation.get("dataset_root", "")).resolve() != dataset_root:
            raise ValueError(f"evaluation dataset root mismatch: {name}")
        if evaluation.get("split") != "test":
            raise ValueError(f"cross-domain comparison requires test split: {name}")
        selected_confidence = float(threshold.get("selected_confidence", math.nan))
        if not math.isclose(
            float(evaluation.get("confidence", math.nan)),
            selected_confidence,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"evaluation did not use its frozen threshold: {name}")
        model_path = Path(evaluation.get("model", "")).resolve()
        if model_path != Path(threshold.get("model", "")).resolve():
            raise ValueError(f"evaluation model differs from threshold report: {name}")
        metrics = evaluation.get("metrics")
        if not isinstance(metrics, dict) or any(
            key not in metrics for key in ("tp", "fp", "fn", "precision", "recall", "f1")
        ):
            raise ValueError(f"evaluation lacks complete metrics: {name}")
        runs.append({
            "name": name,
            "model": str(model_path),
            "model_sha256": sha256(model_path),
            "frozen_threshold": selected_confidence,
            "threshold_report": {
                "path": str(threshold_path),
                "sha256": sha256(threshold_path),
                "selection_rule": threshold.get("selection_rule"),
            },
            "evaluation_report": {
                "path": str(evaluation_path),
                "sha256": sha256(evaluation_path),
            },
            "ground_truth_count": evaluation.get("ground_truth_count"),
            "prediction_count": evaluation.get("prediction_count"),
            "metrics": metrics,
        })

    ranking = [
        run["name"]
        for run in sorted(runs, key=lambda run: (-run["metrics"]["f1"], run["name"]))
    ]
    report = {
        "schema": "cigwastenet-cross-domain-comparison/1",
        "evidence_scope": "external_public_test_diagnostic",
        "dataset_report": {
            "path": str(dataset_report_path),
            "sha256": sha256(dataset_report_path),
            "dataset_fingerprint_sha256": dataset_report[
                "dataset_fingerprint_sha256"
            ],
        },
        "source_structural_audit": {
            "path": str(structural_audit_path),
            "sha256": sha256(structural_audit_path),
            "repository_commit": structural["repository_commit"],
        },
        "semantic_alignment": {
            "path": str(semantic_alignment_path),
            "sha256": sha256(semantic_alignment_path),
            "qualified": semantic["qualified"],
            "decision": semantic["decision"],
        },
        "image_size": image_size,
        "runs": runs,
        "diagnostic_f1_ranking": ranking,
        "best_observed_run": ranking[0] if ranking else None,
        "target_size_distribution": target_size_distribution(
            dataset_root, image_size
        ),
        "acceptance": {
            "required_precision": 0.95,
            "required_recall": 0.95,
            "required_f1": 0.95,
            "any_run_meets_requirement": any(
                all(run["metrics"][key] >= 0.95 for key in ("precision", "recall", "f1"))
                for run in runs
            ),
        },
        "test_protocol": {
            "status": "opened_once_for_cross_domain_diagnostic",
            "thresholds_selected_before_this_test": True,
            "test_must_not_be_used_for_future_threshold_or_checkpoint_selection": True,
            "ranking_is_diagnostic_not_a_model_selection_authorization": True,
        },
        "qualified_for_target_vehicle": False,
        "conclusion": (
            "The test measures transfer to close-range cigarette-butt crops only. "
            "It is not fallen-leaf evidence, sweepable-surface qualification, a new "
            "selection set, or target-vehicle acceptance."
        ),
    }
    report["comparison_id"] = computed_comparison_id(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bind immutable CigWasteNet cross-domain detector diagnostics"
    )
    parser.add_argument("--dataset-report", required=True)
    parser.add_argument("--structural-audit", required=True)
    parser.add_argument("--semantic-alignment", required=True)
    parser.add_argument(
        "--run", action="append", required=True,
        help="name|evaluation.json|frozen_threshold.json",
    )
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite comparison report: {output}")
    report = build_comparison(
        Path(args.dataset_report),
        Path(args.structural_audit),
        Path(args.semantic_alignment),
        args.run,
        image_size=args.image_size,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "comparison_id": report["comparison_id"],
        "diagnostic_f1_ranking": report["diagnostic_f1_ranking"],
        "any_run_meets_requirement": report["acceptance"][
            "any_run_meets_requirement"
        ],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
