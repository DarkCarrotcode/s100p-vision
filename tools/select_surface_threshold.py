from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.predict_surface_validation import SCHEMA as PREDICTION_SCHEMA
from tools.prepare_vehicle_video import sha256_file


ANNOTATION_SCHEMA = "sanitation-traversable-surface-annotations/1"
EVIDENCE_SCHEMA = "sanitation-traversable-surface-evidence/1"


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _parse_reviewed_utc(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("surface annotations require reviewed_utc")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("surface reviewed_utc must include a timezone")
    return value


def _metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "nontraversable_recall": tn / (tn + fp) if tn + fp else 0.0,
    }


def select_threshold(
    capture_path: Path,
    split_path: Path,
    annotation_path: Path,
    prediction_path: Path,
    output_path: Path,
    *,
    minimum_threshold: float = 0.05,
    maximum_threshold: float = 0.95,
    step: float = 0.01,
    minimum_traversable_iou: float = 0.50,
    minimum_nontraversable_recall: float = 0.95,
) -> dict:
    paths = [path.resolve() for path in (
        capture_path, split_path, annotation_path, prediction_path
    )]
    capture_path, split_path, annotation_path, prediction_path = paths
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite surface evidence: {output_path}")
    if not (
        0.0 < minimum_threshold <= maximum_threshold < 1.0
        and step > 0.0
        and 0.0 <= minimum_traversable_iou <= 1.0
        and 0.0 <= minimum_nontraversable_recall <= 1.0
    ):
        raise ValueError("invalid surface threshold range or metric constraints")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if capture.get("schema") != "sanitation-target-capture/1" or not _is_sha256(fingerprint):
        raise ValueError("capture manifest schema/fingerprint is invalid")
    if annotations.get("schema") != ANNOTATION_SCHEMA:
        raise ValueError("unsupported surface annotation schema")
    if annotations.get("evidence_scope") != "target_vehicle" or annotations.get("split") != "val":
        raise ValueError("surface annotations must be target_vehicle validation-only")
    if annotations.get("capture_dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("surface annotation fingerprint differs from capture")
    expected_input_hashes = {
        "capture_manifest": sha256_file(capture_path),
        "group_splits": sha256_file(split_path),
    }
    if annotations.get("inputs_sha256") != expected_input_hashes:
        raise ValueError("surface annotation input hashes differ from current inputs")
    reviewer = annotations.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("surface annotations require a named reviewer")
    reviewed_utc = _parse_reviewed_utc(annotations.get("reviewed_utc"))
    if predictions.get("schema") != PREDICTION_SCHEMA:
        raise ValueError("unsupported surface prediction schema")
    if predictions.get("split") != "val" or predictions.get("ground_truth_read_during_inference") is not False:
        raise ValueError("surface predictions must be model-only validation output")
    if predictions.get("capture_dataset_fingerprint_sha256") != fingerprint:
        raise ValueError("surface prediction fingerprint differs from capture")
    if predictions.get("inputs_sha256") != expected_input_hashes:
        raise ValueError("surface prediction input hashes differ from current inputs")

    frame_rows = capture.get("frames")
    if not isinstance(frame_rows, list):
        raise ValueError("capture frames must be a list")
    frame_ids = [str(row.get("image_id", "")) for row in frame_rows]
    if any(not image_id for image_id in frame_ids) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("capture image_id values must be nonempty and unique")
    frames = dict(zip(frame_ids, frame_rows))
    capture_groups = {str(row.get("capture_group")) for row in frame_rows}
    missing_groups = sorted(capture_groups - set(splits))
    if missing_groups:
        raise ValueError(f"capture groups have no split assignment: {missing_groups}")
    if any(value not in {"train", "val", "test"} for value in splits.values()):
        raise ValueError("group split values must be train, val or test")
    validation_ids = {
        image_id for image_id, row in frames.items()
        if splits.get(str(row.get("capture_group"))) == "val"
    }
    test_ids = {
        image_id for image_id, row in frames.items()
        if splits.get(str(row.get("capture_group"))) == "test"
    }
    if not validation_ids:
        raise ValueError("group splits contain no validation frames")
    annotation_rows = annotations.get("frames")
    prediction_rows = predictions.get("images")
    if not isinstance(annotation_rows, list) or not isinstance(prediction_rows, list):
        raise ValueError("surface annotation/prediction frames must be lists")
    annotation_by_id = {str(row.get("image_id")): row for row in annotation_rows}
    prediction_by_id = {str(row.get("image_id")): row for row in prediction_rows}
    if len(annotation_by_id) != len(annotation_rows) or set(annotation_by_id) != validation_ids:
        raise ValueError("surface annotations must contain exactly all validation frames")
    if len(prediction_by_id) != len(prediction_rows) or set(prediction_by_id) != validation_ids:
        raise ValueError("surface predictions must contain exactly all validation frames")
    if set(annotation_by_id) & test_ids or set(prediction_by_id) & test_ids:
        raise ValueError("surface threshold selection must never read frozen test frames")

    prediction_root = prediction_path.parent.resolve()
    annotation_root = annotation_path.parent.resolve()
    cached = []
    locked_masks = []
    locked_probabilities = []
    for image_id in sorted(validation_ids):
        frame = frames[image_id]
        annotation = annotation_by_id[image_id]
        prediction = prediction_by_id[image_id]
        expected_shape = (int(frame["height"]), int(frame["width"]))
        if not (
            annotation.get("image_sha256") == frame.get("sha256")
            and int(annotation.get("width", -1)) == expected_shape[1]
            and int(annotation.get("height", -1)) == expected_shape[0]
            and str(annotation.get("capture_group")) == str(frame.get("capture_group"))
        ):
            raise ValueError(f"surface annotation image provenance differs from capture: {image_id}")
        if not (
            prediction.get("image_sha256") == frame.get("sha256")
            and int(prediction.get("width", -1)) == expected_shape[1]
            and int(prediction.get("height", -1)) == expected_shape[0]
            and str(prediction.get("capture_group")) == str(frame.get("capture_group"))
        ):
            raise ValueError(f"surface prediction image provenance differs from capture: {image_id}")
        mask_path = (annotation_root / str(annotation.get("mask", ""))).resolve()
        try:
            mask_path.relative_to(annotation_root)
        except ValueError as error:
            raise ValueError(f"surface mask escapes annotation directory: {image_id}") from error
        if not mask_path.is_file() or sha256_file(mask_path) != annotation.get("mask_sha256"):
            raise ValueError(f"surface mask is missing or changed: {image_id}")
        with Image.open(mask_path) as handle:
            if handle.mode not in {"1", "L"} or handle.size != (expected_shape[1], expected_shape[0]):
                raise ValueError(f"surface mask contract mismatch: {image_id}")
            values = np.asarray(handle.convert("L"), dtype=np.uint8)
        if not np.all(np.isin(np.unique(values), (0, 255))):
            raise ValueError(f"surface mask is not binary: {image_id}")
        metadata = prediction.get("probability")
        if not isinstance(metadata, dict):
            raise ValueError(f"surface probability metadata is missing: {image_id}")
        sidecar = (prediction_root / str(metadata.get("path", ""))).resolve()
        try:
            sidecar.relative_to(prediction_root)
        except ValueError as error:
            raise ValueError(f"surface probability escapes prediction directory: {image_id}") from error
        if not sidecar.is_file() or sha256_file(sidecar) != metadata.get("sha256"):
            raise ValueError(f"surface probability is missing or changed: {image_id}")
        with np.load(sidecar, allow_pickle=False) as payload:
            if set(payload.files) != {"probability_u16"}:
                raise ValueError(f"surface probability arrays are invalid: {image_id}")
            encoded = np.asarray(payload["probability_u16"])
        if encoded.dtype != np.uint16 or encoded.shape != expected_shape:
            raise ValueError(f"surface probability contract mismatch: {image_id}")
        cached.append((encoded.astype(np.float32) / 65535.0, values.astype(bool)))
        locked_masks.append({
            "image_id": image_id, "path": str(mask_path), "sha256": annotation["mask_sha256"]
        })
        locked_probabilities.append({
            "image_id": image_id, "path": str(sidecar), "sha256": metadata["sha256"]
        })

    count = int(math.floor((maximum_threshold - minimum_threshold) / step + 1e-12))
    candidates = [round(minimum_threshold + index * step, 10) for index in range(count + 1)]
    sweep = []
    for threshold in candidates:
        tp = fp = fn = tn = 0
        for probability, truth in cached:
            predicted = probability >= threshold
            tp += int(np.count_nonzero(predicted & truth))
            fp += int(np.count_nonzero(predicted & ~truth))
            fn += int(np.count_nonzero(~predicted & truth))
            tn += int(np.count_nonzero(~predicted & ~truth))
        sweep.append({"threshold": threshold, **_metrics(tp, fp, fn, tn)})
    feasible = [
        row for row in sweep
        if row["iou"] >= minimum_traversable_iou
        and row["nontraversable_recall"] >= minimum_nontraversable_recall
    ]
    if feasible:
        selected = max(feasible, key=lambda row: (
            row["f1"], row["iou"], row["nontraversable_recall"], row["threshold"]
        ))
        reason = "maximum validation F1 among thresholds satisfying both hard constraints"
    else:
        selected = max(sweep, key=lambda row: (
            min(
                row["iou"] / max(minimum_traversable_iou, 1e-12),
                row["nontraversable_recall"] / max(minimum_nontraversable_recall, 1e-12),
            ),
            row["f1"], row["iou"], row["threshold"],
        ))
        reason = "constraints unmet; diagnostic point maximizes the weaker normalized constraint"
    constraints = {
        "traversable_iou": selected["iou"] >= minimum_traversable_iou,
        "nontraversable_recall": (
            selected["nontraversable_recall"] >= minimum_nontraversable_recall
        ),
    }
    model = predictions.get("model_provenance")
    if not isinstance(model, dict) or model.get("runtime_backend") != "s100p-hbm":
        raise ValueError("surface predictions lack final S100P HBM provenance")
    contract = model.get("runtime_contract")
    contract_sha = model.get("runtime_contract_sha256")
    if not isinstance(contract, dict) or contract.get("schema") != "sanitation-s100p-hbm-runtime-contract/1":
        raise ValueError("surface predictions lack an HBM runtime contract")
    actual_contract_sha = hashlib.sha256(json.dumps(
        contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if contract_sha != actual_contract_sha or not _is_sha256(model.get("sha256")):
        raise ValueError("surface prediction model/runtime contract hashes are invalid")
    model_path = Path(str(model.get("path", ""))).resolve()
    if not model_path.is_file() or sha256_file(model_path) != model["sha256"]:
        raise ValueError("surface prediction HBM file is missing or changed")

    evidence = {
        "schema": EVIDENCE_SCHEMA,
        "evidence_scope": "target_vehicle",
        "qualified": all(constraints.values()),
        "source_method": "semantic_model_validation",
        "validation_frames": len(validation_ids),
        "dataset_fingerprint_sha256": fingerprint,
        "constraints_met": constraints,
        "frozen_threshold": selected["threshold"],
        "metrics": selected,
        "requirements": {
            "minimum_traversable_iou": minimum_traversable_iou,
            "minimum_nontraversable_recall": minimum_nontraversable_recall,
        },
        "selection_reason": reason,
        "model_provenance": model,
        "review": {"reviewer": reviewer.strip(), "reviewed_utc": reviewed_utc},
        "inputs_sha256": {
            **expected_input_hashes,
            "annotations": sha256_file(annotation_path),
            "predictions": sha256_file(prediction_path),
        },
        "locked_masks": locked_masks,
        "locked_probabilities": locked_probabilities,
        "sweep": sweep,
        "policy": (
            "Threshold selected from validation only. If qualified is false this file "
            "is diagnostic and SequenceProcessor will reject target-vehicle use."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze final HBM traversable-surface threshold using target validation only"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-threshold", type=float, default=0.05)
    parser.add_argument("--maximum-threshold", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--minimum-traversable-iou", type=float, default=0.50)
    parser.add_argument("--minimum-nontraversable-recall", type=float, default=0.95)
    args = parser.parse_args()
    evidence = select_threshold(
        Path(args.capture_manifest), Path(args.group_splits), Path(args.annotations),
        Path(args.predictions), Path(args.output),
        minimum_threshold=args.minimum_threshold,
        maximum_threshold=args.maximum_threshold,
        step=args.step,
        minimum_traversable_iou=args.minimum_traversable_iou,
        minimum_nontraversable_recall=args.minimum_nontraversable_recall,
    )
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "output_sha256": sha256_file(Path(args.output).resolve()),
        "qualified": evidence["qualified"],
        "frozen_threshold": evidence["frozen_threshold"],
        "metrics": evidence["metrics"],
        "constraints_met": evidence["constraints_met"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
