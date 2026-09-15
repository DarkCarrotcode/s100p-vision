from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.predict_surface_test import SCHEMA as TEST_PREDICTION_SCHEMA
from tools.prepare_vehicle_video import sha256_file
from tools.select_surface_threshold import ANNOTATION_SCHEMA, EVIDENCE_SCHEMA, _metrics


SCHEMA = "sanitation-traversable-surface-test-evaluation/1"


def _canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def _reviewed_time(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("test surface annotations require reviewed_utc")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("test surface reviewed_utc must include a timezone")
    return value


def evaluate_test(
    capture_path: Path,
    split_path: Path,
    evidence_path: Path,
    annotation_path: Path,
    prediction_path: Path,
    output_path: Path,
    *,
    minimum_test_frames: int = 1000,
    minimum_test_capture_groups: int = 10,
) -> dict[str, Any]:
    capture_path, split_path, evidence_path, annotation_path, prediction_path = [
        path.resolve() for path in (
            capture_path, split_path, evidence_path, annotation_path, prediction_path
        )
    ]
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite surface test evaluation: {output_path}")
    if minimum_test_frames <= 0 or minimum_test_capture_groups <= 0:
        raise ValueError("surface test support requirements must be positive")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if capture.get("schema") != "sanitation-target-capture/1":
        raise ValueError("unsupported target capture schema")
    expected_inputs = {
        "capture_manifest": sha256_file(capture_path),
        "group_splits": sha256_file(split_path),
    }
    if not (
        evidence.get("schema") == EVIDENCE_SCHEMA
        and evidence.get("evidence_scope") == "target_vehicle"
        and evidence.get("qualified") is True
        and evidence.get("dataset_fingerprint_sha256") == fingerprint
        and evidence.get("constraints_met")
        == {"traversable_iou": True, "nontraversable_recall": True}
        and evidence.get("inputs_sha256", {}).get("capture_manifest")
        == expected_inputs["capture_manifest"]
        and evidence.get("inputs_sha256", {}).get("group_splits")
        == expected_inputs["group_splits"]
    ):
        raise ValueError("test evaluation requires matching qualified validation evidence")
    threshold = evidence.get("frozen_threshold")
    requirements = evidence.get("requirements")
    if not (
        isinstance(threshold, (int, float))
        and 0.0 < float(threshold) < 1.0
        and isinstance(requirements, dict)
        and isinstance(requirements.get("minimum_traversable_iou"), (int, float))
        and isinstance(requirements.get("minimum_nontraversable_recall"), (int, float))
    ):
        raise ValueError("validation evidence threshold/requirements are invalid")
    if not (
        annotations.get("schema") == ANNOTATION_SCHEMA
        and annotations.get("evidence_scope") == "target_vehicle"
        and annotations.get("split") == "test"
        and annotations.get("capture_dataset_fingerprint_sha256") == fingerprint
        and annotations.get("inputs_sha256") == expected_inputs
        and isinstance(annotations.get("reviewer"), str)
        and annotations["reviewer"].strip()
    ):
        raise ValueError("surface annotations must be reviewed target_vehicle test-only truth")
    reviewed_utc = _reviewed_time(annotations.get("reviewed_utc"))
    if not (
        predictions.get("schema") == TEST_PREDICTION_SCHEMA
        and predictions.get("split") == "test"
        and predictions.get("ground_truth_read_during_inference") is False
        and predictions.get("capture_dataset_fingerprint_sha256") == fingerprint
        and predictions.get("inputs_sha256")
        == {**expected_inputs, "validation_evidence": sha256_file(evidence_path)}
        and isinstance(predictions.get("frozen_threshold"), (int, float))
        and math.isclose(
            float(predictions.get("frozen_threshold", float("nan"))),
            float(threshold),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("test predictions are not the matching sealed model-only run")
    frozen_model = evidence.get("model_provenance")
    test_model = predictions.get("model_provenance")
    if not isinstance(frozen_model, dict) or test_model != frozen_model:
        raise ValueError("test surface model provenance differs from validation")
    contract = frozen_model.get("runtime_contract")
    model_path = Path(str(frozen_model.get("path", ""))).resolve()
    if not (
        frozen_model.get("runtime_backend") == "s100p-hbm"
        and isinstance(contract, dict)
        and contract.get("schema") == "sanitation-s100p-hbm-runtime-contract/1"
        and frozen_model.get("runtime_contract_sha256") == _canonical_sha256(contract)
        and model_path.is_file()
        and sha256_file(model_path) == frozen_model.get("sha256")
    ):
        raise ValueError("validation-frozen surface HBM is missing, changed or invalid")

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
    test_ids = {
        image_id for image_id, row in frames.items()
        if splits.get(str(row.get("capture_group"))) == "test"
    }
    if not test_ids:
        raise ValueError("group splits contain no frozen test frames")
    annotation_rows = annotations.get("frames")
    prediction_rows = predictions.get("images")
    if not isinstance(annotation_rows, list) or not isinstance(prediction_rows, list):
        raise ValueError("test annotation/prediction frames must be lists")
    annotation_by_id = {str(row.get("image_id")): row for row in annotation_rows}
    prediction_by_id = {str(row.get("image_id")): row for row in prediction_rows}
    if (
        len(annotation_by_id) != len(annotation_rows)
        or set(annotation_by_id) != test_ids
        or len(prediction_by_id) != len(prediction_rows)
        or set(prediction_by_id) != test_ids
    ):
        raise ValueError("test truth and predictions must contain exactly all frozen test frames")

    annotation_root = annotation_path.parent.resolve()
    prediction_root = prediction_path.parent.resolve()
    tp = fp = fn = tn = 0
    locked_masks = []
    locked_probabilities = []
    for image_id in sorted(test_ids):
        frame = frames[image_id]
        annotation = annotation_by_id[image_id]
        prediction = prediction_by_id[image_id]
        expected_shape = (int(frame["height"]), int(frame["width"]))
        expected_group = str(frame["capture_group"])
        if not (
            annotation.get("image_sha256") == frame.get("sha256")
            and annotation.get("capture_group") == expected_group
            and int(annotation.get("width", -1)) == expected_shape[1]
            and int(annotation.get("height", -1)) == expected_shape[0]
            and prediction.get("image_sha256") == frame.get("sha256")
            and prediction.get("capture_group") == expected_group
            and int(prediction.get("width", -1)) == expected_shape[1]
            and int(prediction.get("height", -1)) == expected_shape[0]
        ):
            raise ValueError(f"test frame provenance differs from capture: {image_id}")
        mask_path = (annotation_root / str(annotation.get("mask", ""))).resolve()
        probability_meta = prediction.get("probability")
        if not isinstance(probability_meta, dict):
            raise ValueError(f"test probability metadata is missing: {image_id}")
        probability_path = (
            prediction_root / str(probability_meta.get("path", ""))
        ).resolve()
        try:
            mask_path.relative_to(annotation_root)
            probability_path.relative_to(prediction_root)
        except ValueError as error:
            raise ValueError(f"test sidecar escapes its evidence directory: {image_id}") from error
        if not mask_path.is_file() or sha256_file(mask_path) != annotation.get("mask_sha256"):
            raise ValueError(f"test mask is missing or changed: {image_id}")
        if (
            not probability_path.is_file()
            or sha256_file(probability_path) != probability_meta.get("sha256")
        ):
            raise ValueError(f"test probability is missing or changed: {image_id}")
        with Image.open(mask_path) as handle:
            if handle.mode not in {"1", "L"} or handle.size != (
                expected_shape[1], expected_shape[0]
            ):
                raise ValueError(f"test mask contract mismatch: {image_id}")
            truth = np.asarray(handle.convert("L"), dtype=np.uint8)
        if not np.all(np.isin(np.unique(truth), (0, 255))):
            raise ValueError(f"test mask is not binary: {image_id}")
        with np.load(probability_path, allow_pickle=False) as payload:
            if set(payload.files) != {"probability_u16"}:
                raise ValueError(f"test probability arrays are invalid: {image_id}")
            encoded = np.asarray(payload["probability_u16"])
        if encoded.dtype != np.uint16 or encoded.shape != expected_shape:
            raise ValueError(f"test probability contract mismatch: {image_id}")
        predicted = encoded.astype(np.float32) / 65535.0 >= float(threshold)
        positive = truth.astype(bool)
        tp += int(np.count_nonzero(predicted & positive))
        fp += int(np.count_nonzero(predicted & ~positive))
        fn += int(np.count_nonzero(~predicted & positive))
        tn += int(np.count_nonzero(~predicted & ~positive))
        locked_masks.append({
            "image_id": image_id, "path": str(mask_path),
            "sha256": annotation["mask_sha256"],
        })
        locked_probabilities.append({
            "image_id": image_id, "path": str(probability_path),
            "sha256": probability_meta["sha256"],
        })
    metrics = {"threshold": float(threshold), **_metrics(tp, fp, fn, tn)}
    test_capture_groups = len({
        str(frames[image_id]["capture_group"]) for image_id in test_ids
    })
    result_requirements = {
        **requirements,
        "minimum_test_frames": minimum_test_frames,
        "minimum_test_capture_groups": minimum_test_capture_groups,
    }
    checks = {
        "traversable_iou": (
            metrics["iou"] >= float(requirements["minimum_traversable_iou"])
        ),
        "nontraversable_recall": (
            metrics["nontraversable_recall"]
            >= float(requirements["minimum_nontraversable_recall"])
        ),
        "minimum_test_frames": len(test_ids) >= minimum_test_frames,
        "minimum_test_capture_groups": (
            test_capture_groups >= minimum_test_capture_groups
        ),
    }
    result = {
        "schema": SCHEMA,
        "evidence_scope": "target_vehicle_frozen_test",
        "qualified": all(checks.values()),
        "dataset_fingerprint_sha256": fingerprint,
        "test_frames": len(test_ids),
        "test_capture_groups": test_capture_groups,
        "frozen_threshold": float(threshold),
        "metrics": metrics,
        "requirements": result_requirements,
        "checks": checks,
        "model_provenance": frozen_model,
        "test_review": {
            "reviewer": annotations["reviewer"].strip(),
            "reviewed_utc": reviewed_utc,
        },
        "inputs_sha256": {
            **expected_inputs,
            "validation_evidence": sha256_file(evidence_path),
            "test_annotations": sha256_file(annotation_path),
            "test_predictions": sha256_file(prediction_path),
        },
        "locked_masks": locked_masks,
        "locked_probabilities": locked_probabilities,
        "policy": (
            "One-shot evaluation of sealed test probabilities at the validation-frozen "
            "threshold. This report does not select or modify a threshold."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reveal reviewed target test masks and evaluate the frozen surface HBM once"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--validation-evidence", required=True)
    parser.add_argument("--test-annotations", required=True)
    parser.add_argument("--test-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-test-frames", type=int, default=1000)
    parser.add_argument("--minimum-test-capture-groups", type=int, default=10)
    args = parser.parse_args()
    result = evaluate_test(
        Path(args.capture_manifest),
        Path(args.group_splits),
        Path(args.validation_evidence),
        Path(args.test_annotations),
        Path(args.test_predictions),
        Path(args.output),
        minimum_test_frames=args.minimum_test_frames,
        minimum_test_capture_groups=args.minimum_test_capture_groups,
    )
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "output_sha256": sha256_file(Path(args.output).resolve()),
        "qualified": result["qualified"],
        "test_frames": result["test_frames"],
        "metrics": result["metrics"],
        "checks": result["checks"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
