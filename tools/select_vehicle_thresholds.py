from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.evaluation import bbox_iou
from sanitation_vision.vehicle_acceptance import CLASS_NAMES, match_instances, normalize_coco, polygon_iou
from tools.finalize_vehicle_dataset import DATASET_RELEASE_SCHEMA, REVIEW_SIGNOFF_SCHEMA
from tools.prepare_vehicle_video import sha256_file


def validate_model_provenance(
    model_provenance: Any,
    *,
    minimum_threshold: float,
) -> dict[str, dict[str, Any]]:
    required_models = {"litter_search", "leaf_coverage", "obstacle_semantic"}
    if not isinstance(model_provenance, dict) or set(model_provenance) != required_models:
        raise ValueError(
            f"validation predictions must bind exactly these model roles: {sorted(required_models)}"
        )
    for role, model in model_provenance.items():
        digest = model.get("sha256") if isinstance(model, dict) else None
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"validation prediction model provenance lacks SHA-256: {role}")
        inference_floor = model.get("inference_floor") if isinstance(model, dict) else None
        if not isinstance(inference_floor, (int, float)):
            raise ValueError(
                f"validation prediction model provenance lacks inference_floor: {role}"
            )
        if not 0.0 <= float(inference_floor) <= minimum_threshold:
            raise ValueError(
                f"validation prediction inference_floor for {role} exceeds "
                f"--minimum-threshold ({inference_floor} > {minimum_threshold}); "
                "rerun validation inference at a sufficiently low floor"
            )
        runtime_backend = model.get("runtime_backend")
        if runtime_backend not in {"ultralytics", "s100p-hbm"}:
            raise ValueError(
                f"validation prediction model provenance lacks runtime_backend: {role}"
            )
        if runtime_backend == "s100p-hbm":
            contract = model.get("runtime_contract")
            contract_digest = model.get("runtime_contract_sha256")
            if not isinstance(contract, dict) or contract.get("schema") != (
                "sanitation-s100p-hbm-runtime-contract/1"
            ):
                raise ValueError(
                    f"validation prediction lacks a valid HBM runtime contract: {role}"
                )
            serialized = json.dumps(
                contract,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            actual_digest = hashlib.sha256(serialized).hexdigest()
            if contract_digest != actual_digest:
                raise ValueError(
                    f"validation prediction HBM runtime contract hash is invalid: {role}"
                )
        expected_protocol = {
            "litter_search": {"yolo-detect"},
            "leaf_coverage": {"yolo-seg", "semantic-logits"},
            "obstacle_semantic": {"yolo-seg"},
        }[role]
        if model.get("model_protocol") not in expected_protocol:
            raise ValueError(
                f"validation prediction model provenance lacks a valid model_protocol: {role}"
            )
    backends = {str(model["runtime_backend"]) for model in model_provenance.values()}
    if len(backends) != 1:
        raise ValueError(
            f"validation prediction mixes runtime backends across model roles: {sorted(backends)}"
        )
    return model_provenance


def select_class_threshold(
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    label: str,
    candidates: list[float],
    minimum_recall: float,
) -> dict[str, Any]:
    truth = [row for row in ground_truth if row["label"] == label]
    predicted = [row for row in predictions if row["label"] == label]
    overlap: Callable[[dict[str, Any], dict[str, Any]], float]
    metric_name: str
    if label == "litter":
        overlap = lambda prediction, target: bbox_iou(prediction["bbox_xyxy"], target["bbox_xyxy"])
        metric_name = "box_iou_0.5"
    else:
        overlap = polygon_iou
        metric_name = "mask_iou_0.5"
    sweep: list[dict[str, Any]] = []
    for threshold in candidates:
        metrics, _ = match_instances(
            truth,
            [row for row in predicted if row["score"] >= threshold],
            overlap,
            0.50,
        )
        row = {"threshold": threshold, **metrics["per_class"][label]}
        sweep.append(row)
    feasible = [row for row in sweep if row["recall"] >= minimum_recall]
    if feasible:
        selected = max(feasible, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
        reason = "maximum F1 among validation points satisfying minimum recall"
    else:
        selected = max(sweep, key=lambda row: (row["recall"], row["f1"], row["precision"], row["threshold"]))
        reason = "recall constraint unmet; selected maximum validation recall, then F1"
    return {
        "label": label,
        "matching": metric_name,
        "minimum_recall": minimum_recall,
        "constraint_met": bool(feasible),
        "selected": selected,
        "selection_reason": reason,
        "ground_truth_instances": len(truth),
        "prediction_candidates": len(predicted),
        "sweep": sweep,
    }


def _semantic_truth_mask(
    truth: list[dict[str, Any]], image_id: str, width: int, height: int
) -> np.ndarray:
    canvas = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for row in truth:
        if row["image_id"] != image_id or row["label"] != "leaf":
            continue
        for polygon in row["polygons"]:
            draw.polygon(
                [
                    (polygon[index], polygon[index + 1])
                    for index in range(0, len(polygon), 2)
                ],
                fill=1,
            )
    return np.asarray(canvas, dtype=bool)


def select_semantic_leaf_threshold(
    truth: list[dict[str, Any]],
    prediction_images: dict[str, dict[str, Any]],
    prediction_path: Path,
    validation_ids: set[str],
    candidates: list[float],
    minimum_recall: float,
) -> dict[str, Any]:
    cached: list[tuple[np.ndarray, np.ndarray]] = []
    locked_files: list[dict[str, Any]] = []
    probability_root = prediction_path.parent.resolve()
    for image_id in sorted(validation_ids):
        image = prediction_images[image_id]
        metadata = image.get("leaf_probability")
        if not isinstance(metadata, dict) or metadata.get("schema") != (
            "sanitation-semantic-probability/1"
        ):
            raise ValueError(f"semantic leaf probability sidecar is missing: {image_id}")
        sidecar = (prediction_path.parent / str(metadata.get("path", ""))).resolve()
        try:
            sidecar.relative_to(probability_root)
        except ValueError as error:
            raise ValueError(f"semantic leaf sidecar escapes prediction directory: {image_id}") from error
        if not sidecar.is_file() or sha256_file(sidecar) != metadata.get("sha256"):
            raise ValueError(f"semantic leaf sidecar is missing or changed: {image_id}")
        with np.load(sidecar, allow_pickle=False) as payload:
            if set(payload.files) != {"probability_u16"}:
                raise ValueError(f"semantic leaf sidecar has unexpected arrays: {image_id}")
            encoded = np.asarray(payload["probability_u16"])
        expected_shape = (int(image["height"]), int(image["width"]))
        if encoded.dtype != np.uint16 or encoded.shape != expected_shape:
            raise ValueError(
                f"semantic leaf sidecar contract mismatch: {image_id}, "
                f"{encoded.dtype} {encoded.shape}"
            )
        probability = encoded.astype(np.float32) / 65535.0
        target = _semantic_truth_mask(
            truth, image_id, expected_shape[1], expected_shape[0]
        )
        cached.append((probability, target))
        locked_files.append(
            {"image_id": image_id, "path": metadata["path"], "sha256": metadata["sha256"]}
        )
    sweep: list[dict[str, Any]] = []
    for threshold in candidates:
        tp = fp = fn = tn = 0
        for probability, target in cached:
            prediction = probability >= threshold
            tp += int(np.count_nonzero(prediction & target))
            fp += int(np.count_nonzero(prediction & ~target))
            fn += int(np.count_nonzero(~prediction & target))
            tn += int(prediction.size - np.count_nonzero(prediction | target))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        sweep.append(
            {
                "threshold": threshold,
                "tp_pixels": tp,
                "fp_pixels": fp,
                "fn_pixels": fn,
                "tn_pixels": tn,
                "precision": precision,
                "recall": recall,
                "iou": iou,
                "f1": f1,
            }
        )
    feasible = [row for row in sweep if row["recall"] >= minimum_recall]
    if feasible:
        selected = max(feasible, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
        reason = "maximum pixel F1 among validation points satisfying minimum pixel recall"
    else:
        selected = max(sweep, key=lambda row: (row["recall"], row["f1"], row["precision"], row["threshold"]))
        reason = "pixel recall constraint unmet; selected maximum validation recall, then F1"
    return {
        "label": "leaf",
        "matching": "dense_pixel_union",
        "minimum_recall": minimum_recall,
        "constraint_met": bool(feasible),
        "selected": selected,
        "selection_reason": reason,
        "ground_truth_instances": sum(
            row["label"] == "leaf" and row["image_id"] in validation_ids
            for row in truth
        ),
        "prediction_candidates": len(cached),
        "probability_encoding": "uint16/65535",
        "probability_files": locked_files,
        "sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Select four class thresholds only on target-vehicle validation groups")
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--dataset-lock", required=True)
    parser.add_argument("--ground-truth", required=True, help="Sealed ground_truth_val.json only")
    parser.add_argument("--predictions", required=True, help="Low-floor validation predictions with scores")
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-threshold", type=float, default=0.01)
    parser.add_argument("--maximum-threshold", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--minimum-recall", type=float, default=0.90)
    args = parser.parse_args()
    if not 0.0 <= args.minimum_threshold <= args.maximum_threshold <= 1.0 or args.step <= 0.0:
        raise SystemExit("threshold range must satisfy 0 <= minimum <= maximum <= 1 and step > 0")

    capture_path = Path(args.capture_manifest).resolve()
    split_path = Path(args.group_splits).resolve()
    lock_path = Path(args.dataset_lock).resolve()
    truth_path = Path(args.ground_truth).resolve()
    prediction_path = Path(args.predictions).resolve()
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    group_splits = json.loads(split_path.read_text(encoding="utf-8"))
    truth_coco = json.loads(truth_path.read_text(encoding="utf-8"))
    prediction_coco = json.loads(prediction_path.read_text(encoding="utf-8"))
    dataset_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    frames = {str(row["image_id"]): row for row in capture.get("frames", [])}
    capture_groups = {str(row.get("capture_group")) for row in frames.values()}
    missing_groups = sorted(capture_groups - set(group_splits))
    if missing_groups:
        raise SystemExit(f"capture groups have no split assignment: {missing_groups}")
    if any(value not in {"train", "val", "test"} for value in group_splits.values()):
        raise SystemExit("group split values must be train, val or test")
    if prediction_coco.get("info", {}).get("capture_dataset_fingerprint_sha256") != capture.get("dataset_fingerprint_sha256"):
        raise SystemExit("prediction COCO fingerprint does not match capture manifest")
    try:
        model_provenance = validate_model_provenance(
            prediction_coco.get("info", {}).get("model_provenance"),
            minimum_threshold=args.minimum_threshold,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if truth_coco.get("info", {}).get("capture_dataset_fingerprint_sha256") != capture.get("dataset_fingerprint_sha256") or truth_coco.get("info", {}).get("split") != "val":
        raise SystemExit("ground truth must be the sealed validation-only COCO for this capture")
    if dataset_lock.get("schema") != DATASET_RELEASE_SCHEMA:
        raise SystemExit("unsupported dataset lock schema")
    if dataset_lock.get("review_signoff_schema") != REVIEW_SIGNOFF_SCHEMA:
        raise SystemExit("dataset lock lacks annotation-bound review signoff provenance")
    reviewed_digest = str(dataset_lock.get("reviewed_coco_canonical_sha256", ""))
    if len(reviewed_digest) != 64:
        raise SystemExit("dataset lock lacks the reviewed COCO canonical digest")
    if dataset_lock.get("capture_dataset_fingerprint_sha256") != capture.get("dataset_fingerprint_sha256"):
        raise SystemExit("dataset lock fingerprint does not match capture manifest")
    locked_inputs = dataset_lock.get("inputs_sha256", {})
    if not locked_inputs.get("review_signoff"):
        raise SystemExit("dataset lock does not seal a review signoff file")
    if locked_inputs.get("capture_manifest") != sha256_file(capture_path):
        raise SystemExit("capture manifest hash differs from dataset lock")
    if locked_inputs.get("group_splits") != sha256_file(split_path):
        raise SystemExit("group split hash differs from dataset lock")
    try:
        relative_truth = truth_path.relative_to(lock_path.parent).as_posix()
    except ValueError as error:
        raise SystemExit("validation truth must be an artifact beside dataset_lock.json") from error
    if dataset_lock.get("artifact_hashes", {}).get(relative_truth) != sha256_file(truth_path):
        raise SystemExit("validation truth hash is not sealed by dataset lock")
    validation_ids = {
        image_id for image_id, row in frames.items()
        if group_splits.get(row.get("capture_group")) == "val"
    }
    test_ids = {
        image_id for image_id, row in frames.items()
        if group_splits.get(row.get("capture_group")) == "test"
    }
    if not validation_ids:
        raise SystemExit("group split file contains no validation frames")
    truth_images, all_truth = normalize_coco(truth_coco)
    prediction_images, all_predictions = normalize_coco(prediction_coco)
    if set(truth_images) != validation_ids:
        raise SystemExit("ground truth must contain exactly validation images; combined/test truth is forbidden")
    if not validation_ids <= set(prediction_images):
        raise SystemExit("validation images are missing from truth or prediction COCO")
    if set(prediction_images) & test_ids:
        raise SystemExit("prediction COCO contains frozen test images; threshold selection must never read test")
    truth = [row for row in all_truth if row["image_id"] in validation_ids]
    predictions = [row for row in all_predictions if row["image_id"] in validation_ids]
    count = int(round((args.maximum_threshold - args.minimum_threshold) / args.step))
    candidates = [round(args.minimum_threshold + index * args.step, 10) for index in range(count + 1)]
    candidates = [value for value in candidates if value <= args.maximum_threshold + 1e-12]
    reports = {}
    leaf_protocol = model_provenance["leaf_coverage"]["model_protocol"]
    for label in CLASS_NAMES:
        if label == "leaf" and leaf_protocol == "semantic-logits":
            try:
                reports[label] = select_semantic_leaf_threshold(
                    truth,
                    prediction_images,
                    prediction_path,
                    validation_ids,
                    candidates,
                    args.minimum_recall,
                )
            except ValueError as error:
                raise SystemExit(str(error)) from error
        else:
            reports[label] = select_class_threshold(
                truth, predictions, label, candidates, args.minimum_recall
            )
    output_payload = {
        "schema": "sanitation-frozen-thresholds/1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_split": "val",
        "dataset_fingerprint_sha256": capture.get("dataset_fingerprint_sha256"),
        "classes": {label: reports[label]["selected"]["threshold"] for label in CLASS_NAMES},
        "model_provenance": model_provenance,
        "constraints_met": {label: reports[label]["constraint_met"] for label in CLASS_NAMES},
        "validation_frames": len(validation_ids),
        "per_class": reports,
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path),
            "group_splits": sha256_file(split_path),
            "ground_truth": sha256_file(truth_path),
            "predictions": sha256_file(prediction_path),
            "dataset_lock": sha256_file(lock_path),
        },
        "policy": "Frozen from validation only. Never rerun or edit after opening frozen test predictions or annotations.",
    }
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite frozen thresholds: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output_payload.items() if key != "per_class"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
