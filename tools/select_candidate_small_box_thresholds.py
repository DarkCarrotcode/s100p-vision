from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from PIL import Image

from sanitation_vision.detectors import decode_drobotics_yolo11
from sanitation_vision.evaluation import evaluate_records
from tools.audit_candidate_resolution_failures import (
    aggregate_frame_counts,
    match_frame,
    recall_by_640_input_stratum,
)
from tools.compare_candidate_runtime_profiles import validate_profile
from tools.run_s100p_onnx import preprocess
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import IMAGE_SUFFIXES, select_threshold, sha256, yolo_truth
from tools.select_candidate_onnx_thresholds import threshold_grid


def prediction_max_side_input_px(
    prediction: dict[str, Any], image_size: tuple[int, int], input_size: int
) -> float:
    width, height = image_size
    if width <= 0 or height <= 0 or input_size <= 0:
        raise ValueError("image and model input dimensions must be positive")
    x1, y1, x2, y2 = (float(value) for value in prediction["bbox_xyxy"])
    scale = min(input_size / width, input_size / height)
    return max(0.0, x2 - x1, y2 - y1) * scale


def filter_size_aware(
    predictions: list[dict[str, Any]],
    *,
    image_sizes: dict[str, tuple[int, int]],
    input_size: int,
    small_cutoff_px: float,
    regular_thresholds: dict[str, float],
    small_thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    unknown = sorted({str(row.get("label")) for row in predictions} - set(EXPECTED_CLASSES))
    if unknown:
        raise ValueError(f"predictions contain unknown classes: {unknown}")
    selected = []
    for row in predictions:
        image_id = str(row["image_id"])
        if image_id not in image_sizes:
            raise ValueError(f"prediction references an unknown image: {image_id}")
        label = str(row["label"])
        maximum_side = prediction_max_side_input_px(row, image_sizes[image_id], input_size)
        threshold = (
            small_thresholds[label]
            if maximum_side <= small_cutoff_px
            else regular_thresholds[label]
        )
        if float(row["score"]) >= threshold:
            selected.append({**row, "runtime_size_bin": "small" if maximum_side <= small_cutoff_px else "regular"})
    return selected


def select_small_threshold(
    *,
    label: str,
    truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    image_sizes: dict[str, tuple[int, int]],
    input_size: int,
    cutoff_px: float,
    regular_threshold: float,
    inference_floor: float,
    step: float,
    minimum_recall: float,
) -> dict[str, Any]:
    if label not in EXPECTED_CLASSES:
        raise ValueError(f"unknown class: {label}")
    if not 0.0 < inference_floor <= regular_threshold < 1.0 or step <= 0.0:
        raise ValueError("invalid threshold search range")
    regular_thresholds = {name: 1.0 for name in EXPECTED_CLASSES}
    regular_thresholds[label] = regular_threshold
    curve = []
    for small_threshold in threshold_grid(inference_floor, regular_threshold, step):
        small_thresholds = {name: 1.0 for name in EXPECTED_CLASSES}
        small_thresholds[label] = small_threshold
        selected_predictions = filter_size_aware(
            [row for row in predictions if row["label"] == label],
            image_sizes=image_sizes,
            input_size=input_size,
            small_cutoff_px=cutoff_px,
            regular_thresholds=regular_thresholds,
            small_thresholds=small_thresholds,
        )
        row = evaluate_records(
            [item for item in truth if item["label"] == label],
            selected_predictions,
            iou_threshold=0.50,
        )["per_class"][label]
        curve.append({"small_threshold": small_threshold, **row})
    selection_curve = [
        {"threshold": row["small_threshold"], **{key: row[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")}}
        for row in curve
    ]
    selected, constraint_met, reason = select_threshold(
        selection_curve, minimum_recall=minimum_recall
    )
    return {
        "regular_threshold": regular_threshold,
        "selected_small_threshold": selected["threshold"],
        "small_prediction_cutoff_input_px": cutoff_px,
        "validation": {key: selected[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
        "minimum_recall": minimum_recall,
        "constraint_met": constraint_met,
        "selection_reason": reason,
        "curve": curve,
    }


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select validation-only lower thresholds for small 960-input prediction boxes while "
            "keeping the frozen regular-box thresholds unchanged"
        )
    )
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--small-cutoff-input-px", type=float, default=18.0)
    parser.add_argument("--step", type=float, default=0.01)
    args = parser.parse_args()
    if args.small_cutoff_input_px <= 0.0 or args.step <= 0.0:
        raise SystemExit("small cutoff and threshold step must be positive")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite small-box threshold evidence: {output}")
    profile_path = args.profile.resolve()
    bundle = validate_profile(profile_path)
    profile = bundle["profile"]
    threshold_report = bundle["threshold_report"]
    if profile["input_shape_nchw"] != [1, 3, 960, 960]:
        raise ValueError("small-box policy currently requires the fixed 960x960 candidate profile")
    artifacts = profile["artifacts"]
    dataset = Path(artifacts["dataset"]["path"]).resolve()
    root = dataset.parent
    images = sorted(
        path
        for path in (root / "images" / "val").iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) != int(threshold_report["validation_images"]):
        raise ValueError("validation image count differs from the frozen runtime thresholds")
    image_sizes: dict[str, tuple[int, int]] = {}
    for image_path in images:
        with Image.open(image_path) as opened:
            image_sizes[image_path.name] = opened.size
    truth = yolo_truth(images, root / "labels" / "val")

    import onnxruntime as ort

    onnx_path = Path(artifacts["onnx"]["path"]).resolve()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = list(session.get_inputs())
    if len(inputs) != 1 or list(inputs[0].shape) != [1, 3, 960, 960]:
        raise ValueError("ONNX input differs from the bound 960 profile")
    predictions: list[dict[str, Any]] = []
    inference_floor = float(threshold_report["inference_floor"])
    nms_iou = float(threshold_report["nms_iou"])
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        tensor = preprocess(image, width=960, height=960)
        outputs = session.run(None, {inputs[0].name: tensor})
        decoded = decode_drobotics_yolo11(
            outputs,
            image_width=image.width,
            image_height=image.height,
            class_names=EXPECTED_CLASSES,
            confidence=inference_floor,
            nms_iou=nms_iou,
            input_width=960,
            input_height=960,
        )
        predictions.extend(
            {"image_id": image_path.name, **detection.to_dict()} for detection in decoded
        )
        print(f"small-box threshold inference {index}/{len(images)}: {image_path.name}")

    regular_thresholds = {
        label: float(threshold_report["classes"][label]["threshold"])
        for label in EXPECTED_CLASSES
    }
    class_policies = {}
    for label in EXPECTED_CLASSES:
        class_policies[label] = select_small_threshold(
            label=label,
            truth=truth,
            predictions=predictions,
            image_sizes=image_sizes,
            input_size=960,
            cutoff_px=args.small_cutoff_input_px,
            regular_threshold=regular_thresholds[label],
            inference_floor=inference_floor,
            step=args.step,
            minimum_recall=float(threshold_report["classes"][label]["minimum_recall"]),
        )
    small_thresholds = {
        label: float(class_policies[label]["selected_small_threshold"])
        for label in EXPECTED_CLASSES
    }
    current_predictions = filter_size_aware(
        predictions,
        image_sizes=image_sizes,
        input_size=960,
        small_cutoff_px=args.small_cutoff_input_px,
        regular_thresholds=regular_thresholds,
        small_thresholds=regular_thresholds,
    )
    experimental_predictions = filter_size_aware(
        predictions,
        image_sizes=image_sizes,
        input_size=960,
        small_cutoff_px=args.small_cutoff_input_px,
        regular_thresholds=regular_thresholds,
        small_thresholds=small_thresholds,
    )
    truth_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    current_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    experimental_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in truth:
        truth_by_image[str(row["image_id"])].append(row)
    for row in current_predictions:
        current_by_image[str(row["image_id"])].append(row)
    for row in experimental_predictions:
        experimental_by_image[str(row["image_id"])].append(row)
    frame_rows = []
    for image_path in images:
        current = match_frame(truth_by_image[image_path.name], current_by_image[image_path.name])
        experimental = match_frame(
            truth_by_image[image_path.name], experimental_by_image[image_path.name]
        )
        frame_rows.append(
            {
                "image_id": image_path.name,
                "image_size": list(image_sizes[image_path.name]),
                "baseline_640": current,
                "candidate_960": experimental,
            }
        )
    current_micro = aggregate_frame_counts(frame_rows, "baseline_640")
    experimental_micro = aggregate_frame_counts(frame_rows, "candidate_960")
    if any(
        int(current_micro[key]) != int(threshold_report["micro"][key])
        for key in ("tp", "fp", "fn")
    ):
        raise ValueError("current scalar thresholds do not reproduce their frozen report")
    stratified = recall_by_640_input_stratum(frame_rows)
    report = {
        "schema": "sanitation-candidate-small-box-thresholds/1",
        "selection_split": "val",
        "public_test_evaluated": False,
        "profile_manifest": _artifact(profile_path),
        "pytorch": artifacts["pytorch"],
        "onnx": artifacts["onnx"],
        "dataset": artifacts["dataset"],
        "dataset_report": artifacts["dataset_report"],
        "input_shape_nchw": [1, 3, 960, 960],
        "preprocess": profile["preprocess"],
        "decoder": profile["postprocess"]["decoder"],
        "nms_iou": nms_iou,
        "inference_floor": inference_floor,
        "policy": {
            "small_prediction_definition": (
                f"decoded box maximum side mapped to the 960 model input <= {args.small_cutoff_input_px:g} px"
            ),
            "cutoff_origin": "fixed 640 small-object boundary 12 px multiplied by 960/640",
            "regular_thresholds_unchanged": regular_thresholds,
            "selected_small_thresholds": small_thresholds,
            "runtime_uses_prediction_geometry_only": True,
        },
        "classes": class_policies,
        "current_scalar_policy_micro": current_micro,
        "experimental_size_aware_policy_micro": experimental_micro,
        "experimental_minus_current": {
            key: float(experimental_micro[key]) - float(current_micro[key])
            for key in ("tp", "fp", "fn", "precision", "recall", "f1")
        },
        "recall_by_640_input_truth_stratum": stratified,
        "all_class_recall_constraints_met": all(
            bool(row["constraint_met"]) for row in class_policies.values()
        ),
        "qualification": {
            "validation_selected_experimental_policy": True,
            "public_test_evaluated": False,
            "runtime_implementation": "not_enabled_in_cleaner_vision",
            "openexplore_int8_hbm": "not_run; repeat selection after HBM inference",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "authorized_for_autonomous_cleaning": False,
            "motion_authorized": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": _artifact(output),
                "policy": report["policy"],
                "current_scalar_policy_micro": current_micro,
                "experimental_size_aware_policy_micro": experimental_micro,
                "experimental_minus_current": report["experimental_minus_current"],
                "recall_by_640_input_truth_stratum": stratified,
                "qualification": report["qualification"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
