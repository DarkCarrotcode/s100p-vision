from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.vehicle_acceptance import CLASS_NAMES, evaluate_vehicle_acceptance
from tools.finalize_vehicle_dataset import DATASET_RELEASE_SCHEMA, REVIEW_SIGNOFF_SCHEMA
from tools.prepare_vehicle_video import sha256_file


DEFAULT_REQUIRED_CONDITIONS = ("backlight", "wet", "leaf_pile", "shadow")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_thresholds(payload: dict[str, Any]) -> dict[str, float]:
    raw = payload.get("classes", payload.get("thresholds", {}))
    thresholds = {str(name): float(value) for name, value in raw.items()}
    if set(thresholds) != set(CLASS_NAMES):
        raise ValueError(f"threshold file must contain exactly {CLASS_NAMES}")
    if any(not 0.0 <= value <= 1.0 for value in thresholds.values()):
        raise ValueError("threshold values must be between zero and one")
    return thresholds


def verify_release_provenance(
    *,
    capture_path: Path,
    ground_truth_path: Path,
    frozen_test_path: Path,
    dataset_lock_path: Path | None,
    capture: dict[str, Any],
    prediction_coco: dict[str, Any],
    frozen_test: dict[str, Any],
    thresholds_payload: dict[str, Any],
    thresholds_path: Path,
    required_runtime_backend: str | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if not fingerprint:
        reasons.append("capture manifest has no dataset fingerprint")
    if frozen_test.get("dataset_fingerprint_sha256") != fingerprint:
        reasons.append("frozen_test fingerprint does not match capture manifest")
    truth_info = _read_json(ground_truth_path).get("info", {})
    if truth_info.get("capture_dataset_fingerprint_sha256") != fingerprint or truth_info.get("split") != "test":
        reasons.append("ground truth must be the sealed test-only COCO for this capture")
    prediction_fingerprint = prediction_coco.get("info", {}).get("capture_dataset_fingerprint_sha256")
    if prediction_fingerprint != fingerprint:
        reasons.append("prediction COCO fingerprint does not match capture manifest")
    threshold_fingerprint = thresholds_payload.get("dataset_fingerprint_sha256")
    if threshold_fingerprint != fingerprint:
        reasons.append("threshold file fingerprint does not match capture manifest")
    if thresholds_payload.get("schema") != "sanitation-frozen-thresholds/1":
        reasons.append("threshold file has an unsupported schema")
    if str(thresholds_payload.get("selection_split", "")).lower() not in {
        "val", "validation"
    }:
        reasons.append("thresholds were not frozen on validation")
    constraints = thresholds_payload.get("constraints_met")
    if not isinstance(constraints, dict) or set(constraints) != set(CLASS_NAMES):
        reasons.append("threshold file lacks complete validation constraints")
    else:
        failed = sorted(label for label, passed in constraints.items() if passed is not True)
        if failed:
            reasons.append(f"validation recall constraint is unmet for: {failed}")
    validation_frames = thresholds_payload.get("validation_frames")
    if not isinstance(validation_frames, int) or validation_frames <= 0:
        reasons.append("threshold file lacks a positive validation frame count")

    prediction_info = prediction_coco.get("info", {})
    if prediction_info.get("thresholds_sha256") != sha256_file(thresholds_path):
        reasons.append("prediction COCO is not bound to the supplied threshold file")
    try:
        frozen_thresholds = _load_thresholds(thresholds_payload)
        prediction_thresholds = {
            str(name): float(value)
            for name, value in prediction_info.get("thresholds", {}).items()
        }
        if prediction_thresholds != frozen_thresholds:
            reasons.append("prediction COCO thresholds differ from the supplied threshold file")
    except (TypeError, ValueError):
        reasons.append("prediction COCO has invalid threshold metadata")

    required_roles = {"litter_search", "leaf_coverage", "obstacle_semantic"}
    frozen_models = thresholds_payload.get("model_provenance")
    prediction_models = prediction_info.get("model_provenance")
    if not isinstance(frozen_models, dict) or set(frozen_models) != required_roles:
        reasons.append("threshold file lacks complete frozen model provenance")
    if not isinstance(prediction_models, dict) or set(prediction_models) != required_roles:
        reasons.append("prediction COCO lacks complete model provenance")
    if (
        isinstance(frozen_models, dict)
        and set(frozen_models) == required_roles
        and isinstance(prediction_models, dict)
        and set(prediction_models) == required_roles
    ):
        for role in sorted(required_roles):
            frozen_model = frozen_models[role]
            prediction_model = prediction_models[role]
            if not isinstance(frozen_model, dict) or not isinstance(prediction_model, dict):
                reasons.append(f"invalid model provenance record: {role}")
                continue
            if frozen_model.get("sha256") != prediction_model.get("sha256"):
                reasons.append(f"test prediction model hash differs from validation: {role}")
            frozen_backend = frozen_model.get("runtime_backend")
            prediction_backend = prediction_model.get("runtime_backend")
            if frozen_backend != prediction_backend:
                reasons.append(f"test runtime backend differs from validation: {role}")
            if required_runtime_backend is not None and prediction_backend != required_runtime_backend:
                reasons.append(
                    f"acceptance requires {required_runtime_backend} prediction provenance: {role}"
                )
            frozen_contract = frozen_model.get("runtime_contract_sha256")
            prediction_contract = prediction_model.get("runtime_contract_sha256")
            for stage, model, digest in (
                ("validation", frozen_model, frozen_contract),
                ("test", prediction_model, prediction_contract),
            ):
                contract = model.get("runtime_contract")
                if frozen_backend != "s100p-hbm":
                    continue
                if not isinstance(contract, dict) or contract.get("schema") != (
                    "sanitation-s100p-hbm-runtime-contract/1"
                ):
                    reasons.append(
                        f"{stage} HBM runtime contract provenance is incomplete: {role}"
                    )
                    continue
                serialized = json.dumps(
                    contract,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                if digest != hashlib.sha256(serialized).hexdigest():
                    reasons.append(f"{stage} HBM runtime contract hash is invalid: {role}")
            if frozen_contract != prediction_contract:
                reasons.append(f"test HBM runtime contract differs from validation: {role}")
    if dataset_lock_path is None:
        reasons.append("dataset_lock.json was not supplied")
    else:
        lock = _read_json(dataset_lock_path)
        if lock.get("schema") != DATASET_RELEASE_SCHEMA:
            reasons.append("unsupported dataset lock schema")
        if lock.get("review_signoff_schema") != REVIEW_SIGNOFF_SCHEMA:
            reasons.append("dataset lock lacks annotation-bound review signoff provenance")
        reviewed_digest = str(lock.get("reviewed_coco_canonical_sha256", ""))
        if len(reviewed_digest) != 64:
            reasons.append("dataset lock lacks the reviewed COCO canonical digest")
        if lock.get("capture_dataset_fingerprint_sha256") != fingerprint:
            reasons.append("dataset lock fingerprint does not match capture manifest")
        expected = lock.get("inputs_sha256", {})
        if not expected.get("review_signoff"):
            reasons.append("dataset lock does not seal a review signoff file")
        if expected.get("capture_manifest") != sha256_file(capture_path):
            reasons.append("capture manifest hash differs from frozen dataset lock")
        ground_truth_digest = sha256_file(ground_truth_path)
        input_match = expected.get("reviewed_coco") == ground_truth_digest
        try:
            relative_ground_truth = ground_truth_path.relative_to(dataset_lock_path.parent).as_posix()
        except ValueError:
            relative_ground_truth = ""
        artifact_match = lock.get("artifact_hashes", {}).get(relative_ground_truth) == ground_truth_digest
        if not input_match and not artifact_match:
            reasons.append("ground truth COCO hash is not sealed by the frozen dataset lock")
        try:
            frozen_relative = frozen_test_path.relative_to(dataset_lock_path.parent).as_posix()
        except ValueError:
            frozen_relative = ""
        if not frozen_relative or lock.get("artifact_hashes", {}).get(frozen_relative) != sha256_file(frozen_test_path):
            reasons.append("frozen_test.json hash is not sealed by the dataset lock")
    frame_by_id = {str(row["image_id"]): row for row in capture.get("frames", [])}
    for row in frozen_test.get("frames", []):
        frame = frame_by_id.get(str(row.get("image_id")))
        if frame is None:
            reasons.append(f"frozen test frame is absent from capture manifest: {row.get('image_id')}")
        elif row.get("image_sha256") != frame.get("sha256"):
            reasons.append(f"frozen test image hash mismatch: {row.get('image_id')}")
    return not reasons, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen target-vehicle litter/leaf/obstacle predictions")
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--ground-truth", required=True, help="Human-reviewed four-class COCO polygon annotations")
    parser.add_argument("--predictions", required=True, help="COCO predictions containing scores and all frozen test images")
    parser.add_argument("--frozen-test", required=True, help="frozen_test.json emitted by finalize_vehicle_dataset.py")
    parser.add_argument("--dataset-lock", help="dataset_lock.json; mandatory for acceptance profile")
    parser.add_argument("--thresholds", required=True, help="Validation-frozen four-class threshold JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", choices=("acceptance", "smoke"), default="acceptance")
    parser.add_argument("--required-conditions", help="Comma-separated tags; acceptance default: backlight,wet,leaf_pile,shadow")
    parser.add_argument("--minimum-test-frames", type=int, default=1000)
    parser.add_argument("--minimum-empty-frames", type=int, default=100)
    parser.add_argument("--minimum-dynamic-instances", type=int, default=100)
    parser.add_argument("--minimum-instances-per-class", type=int, default=100)
    parser.add_argument("--minimum-test-capture-groups", type=int, default=10)
    parser.add_argument("--minimum-test-sessions", type=int, default=3)
    parser.add_argument("--minimum-test-routes", type=int, default=3)
    parser.add_argument("--minimum-class-capture-groups", type=int, default=3)
    parser.add_argument("--minimum-condition-frames", type=int, default=50)
    parser.add_argument("--minimum-condition-capture-groups", type=int, default=3)
    parser.add_argument("--minimum-condition-garbage-instances", type=int, default=20)
    parser.add_argument("--minimum-condition-obstacle-instances", type=int, default=10)
    parser.add_argument("--minimum-condition-empty-frames", type=int, default=10)
    parser.add_argument("--minimum-distance-instances", type=int, default=50)
    parser.add_argument("--minimum-distance-capture-groups", type=int, default=3)
    parser.add_argument("--required-distance-buckets", default="0-3m,3-6m,6-10m")
    parser.add_argument("--required-metric", type=float, default=0.95)
    parser.add_argument("--minimum-per-class-recall", type=float, default=0.90)
    parser.add_argument("--minimum-condition-precision", type=float, default=0.90)
    parser.add_argument("--minimum-condition-recall", type=float, default=0.90)
    parser.add_argument("--minimum-obstacle-iou", type=float, default=0.50)
    parser.add_argument("--maximum-fp-per-1000-frames", type=float, default=50.0)
    parser.add_argument("--maximum-condition-empty-fp-per-1000-frames", type=float, default=50.0)
    parser.add_argument("--bbox-iou", type=float, default=0.50)
    parser.add_argument("--mask-iou", type=float, default=0.50)
    args = parser.parse_args()

    capture_path = Path(args.capture_manifest).resolve()
    ground_truth_path = Path(args.ground_truth).resolve()
    prediction_path = Path(args.predictions).resolve()
    frozen_test_path = Path(args.frozen_test).resolve()
    thresholds_path = Path(args.thresholds).resolve()
    dataset_lock_path = Path(args.dataset_lock).resolve() if args.dataset_lock else None
    capture = _read_json(capture_path)
    ground_truth = _read_json(ground_truth_path)
    predictions = _read_json(prediction_path)
    frozen_test = _read_json(frozen_test_path)
    thresholds_payload = _read_json(thresholds_path)
    thresholds = _load_thresholds(thresholds_payload)
    threshold_selection = str(thresholds_payload.get("selection_split", "")).lower()
    thresholds_frozen_on_validation = threshold_selection in {"val", "validation"}
    provenance_valid, provenance_reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=ground_truth_path,
        frozen_test_path=frozen_test_path,
        dataset_lock_path=dataset_lock_path,
        capture=capture,
        prediction_coco=predictions,
        frozen_test=frozen_test,
        thresholds_payload=thresholds_payload,
        thresholds_path=thresholds_path,
        required_runtime_backend=("s100p-hbm" if args.profile == "acceptance" else None),
    )
    if args.required_conditions is None:
        required_conditions = DEFAULT_REQUIRED_CONDITIONS if args.profile == "acceptance" else ()
    else:
        required_conditions = tuple(value.strip() for value in args.required_conditions.split(",") if value.strip())
    required_distance_buckets = tuple(
        value.strip() for value in args.required_distance_buckets.split(",") if value.strip()
    )
    result = evaluate_vehicle_acceptance(
        capture=capture,
        ground_truth_coco=ground_truth,
        prediction_coco=predictions,
        frozen_test=frozen_test,
        thresholds=thresholds,
        profile=args.profile,
        required_conditions=required_conditions,
        minimum_test_frames=args.minimum_test_frames,
        minimum_empty_frames=args.minimum_empty_frames,
        minimum_dynamic_instances=args.minimum_dynamic_instances,
        minimum_instances_per_class=args.minimum_instances_per_class,
        minimum_test_capture_groups=args.minimum_test_capture_groups,
        minimum_test_sessions=args.minimum_test_sessions,
        minimum_test_routes=args.minimum_test_routes,
        minimum_class_capture_groups=args.minimum_class_capture_groups,
        minimum_condition_frames=args.minimum_condition_frames,
        minimum_condition_capture_groups=args.minimum_condition_capture_groups,
        minimum_condition_garbage_instances=args.minimum_condition_garbage_instances,
        minimum_condition_obstacle_instances=args.minimum_condition_obstacle_instances,
        minimum_condition_empty_frames=args.minimum_condition_empty_frames,
        minimum_distance_instances=args.minimum_distance_instances,
        minimum_distance_capture_groups=args.minimum_distance_capture_groups,
        required_distance_buckets=required_distance_buckets,
        required_metric=args.required_metric,
        minimum_per_class_recall=args.minimum_per_class_recall,
        minimum_condition_precision=args.minimum_condition_precision,
        minimum_condition_recall=args.minimum_condition_recall,
        minimum_obstacle_iou=args.minimum_obstacle_iou,
        maximum_fp_per_1000_frames=args.maximum_fp_per_1000_frames,
        maximum_condition_empty_fp_per_1000_frames=args.maximum_condition_empty_fp_per_1000_frames,
        bbox_iou_threshold=args.bbox_iou,
        mask_iou_threshold=args.mask_iou,
        provenance_valid=provenance_valid,
        thresholds_frozen_on_validation=thresholds_frozen_on_validation,
    )
    result["provenance"] = {
        "valid": provenance_valid,
        "problems": provenance_reasons,
        "capture_manifest_sha256": sha256_file(capture_path),
        "ground_truth_sha256": sha256_file(ground_truth_path),
        "predictions_sha256": sha256_file(prediction_path),
        "frozen_test_sha256": sha256_file(frozen_test_path),
        "thresholds_sha256": sha256_file(thresholds_path),
        "dataset_lock_sha256": sha256_file(dataset_lock_path) if dataset_lock_path else None,
        "runtime_backend": "s100p-hbm" if args.profile == "acceptance" else None,
        "model_provenance": thresholds_payload.get("model_provenance"),
    }
    result["evidence_scope"] = (
        "target_vehicle" if args.profile == "acceptance" else "development"
    )
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(
            f"refusing to overwrite target perception acceptance: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
