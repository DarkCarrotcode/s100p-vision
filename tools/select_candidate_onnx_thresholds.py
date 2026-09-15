from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sanitation_vision.detectors import decode_drobotics_yolo11
from sanitation_vision.evaluation import evaluate_records
from tools.evaluate_candidate_fixed_thresholds import micro_metrics
from tools.evaluate_candidate_onnx_validation import validate_bindings
from tools.run_s100p_onnx import preprocess
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import (
    IMAGE_SUFFIXES,
    select_threshold,
    sha256,
    yolo_truth,
)


def threshold_grid(start: float, stop: float, step: float) -> list[float]:
    count = int(np.floor((stop - start) / step + 1e-9))
    values = [round(start + index * step, 10) for index in range(count + 1)]
    if not values or values[-1] < stop - 1e-9:
        values.append(stop)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze class thresholds on validation predictions from the D-Robotics "
            "127-pad split-head ONNX runtime contract"
        )
    )
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--pytorch-threshold-report", required=True, type=Path)
    parser.add_argument("--equivalence-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inference-floor", type=float, default=0.01)
    parser.add_argument("--maximum-threshold", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--minimum-recall", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    args = parser.parse_args()
    if not (
        0.0 < args.inference_floor <= args.maximum_threshold < 1.0
        and args.step > 0.0
        and 0.0 <= args.minimum_recall <= 1.0
        and 0.0 < args.nms_iou < 1.0
    ):
        raise SystemExit("invalid threshold, recall, step, or NMS range")
    paths = {
        "pytorch": args.pytorch.resolve(),
        "onnx": args.onnx.resolve(),
        "dataset": args.dataset.resolve(),
        "dataset_report": args.dataset_report.resolve(),
        "selection_report": args.selection_report.resolve(),
        "threshold_report": args.pytorch_threshold_report.resolve(),
        "equivalence_report": args.equivalence_report.resolve(),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{name} does not exist: {path}")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite frozen ONNX thresholds: {output}")
    _, pytorch_thresholds, equivalence = validate_bindings(**paths)

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(paths["onnx"]), providers=["CPUExecutionProvider"]
    )
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError("split-head ONNX must expose exactly one input")
    input_shape = tuple(inputs[0].shape)
    if input_shape != tuple(equivalence.get("input_shape", ())) or input_shape[:2] != (1, 3):
        raise ValueError("ONNX input shape does not match the equivalence report")
    root = paths["dataset"].parent
    images = sorted(
        path for path in (root / "images" / "val").iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) != int(pytorch_thresholds.get("validation_images", -1)):
        raise ValueError("validation image count does not match the bound PyTorch thresholds")
    truth = yolo_truth(images, root / "labels" / "val")
    predictions: list[dict] = []
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        tensor = preprocess(image, width=int(input_shape[3]), height=int(input_shape[2]))
        outputs = session.run(None, {inputs[0].name: tensor})
        detections = decode_drobotics_yolo11(
            outputs,
            image_width=image.width,
            image_height=image.height,
            class_names=EXPECTED_CLASSES,
            confidence=args.inference_floor,
            nms_iou=args.nms_iou,
            input_width=int(input_shape[3]),
            input_height=int(input_shape[2]),
        )
        predictions.extend(
            {"image_id": image_path.name, **detection.to_dict()}
            for detection in detections
        )
        print(f"validation ONNX threshold inference {index}/{len(images)}: {image_path.name}")

    scan = threshold_grid(args.inference_floor, args.maximum_threshold, args.step)
    classes: dict[str, dict] = {}
    selected_rows: dict[str, dict] = {}
    for label in EXPECTED_CLASSES:
        label_truth = [row for row in truth if row["label"] == label]
        label_predictions = [row for row in predictions if row["label"] == label]
        curve = []
        for threshold in scan:
            metrics = evaluate_records(
                label_truth,
                [row for row in label_predictions if float(row["score"]) >= threshold],
                iou_threshold=0.50,
            )["per_class"][label]
            curve.append({"threshold": threshold, **metrics})
        selected, constraint_met, reason = select_threshold(
            curve, minimum_recall=args.minimum_recall
        )
        selected_rows[label] = selected
        classes[label] = {
            "threshold": selected["threshold"],
            "validation": {key: selected[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "minimum_recall": args.minimum_recall,
            "constraint_met": constraint_met,
            "selection_reason": reason,
            "truth_instances": len(label_truth),
            "prediction_candidates": len(label_predictions),
            "pytorch_threshold_reference": {
                "threshold": pytorch_thresholds["classes"][label]["threshold"],
                "validation": pytorch_thresholds["classes"][label]["validation"],
            },
            "curve": curve,
        }
    report = {
        "schema": "sanitation-candidate-onnx-thresholds/1",
        "selection_split": "val",
        "public_test_evaluated": False,
        "pytorch": str(paths["pytorch"]),
        "pytorch_sha256": sha256(paths["pytorch"]),
        "onnx": str(paths["onnx"]),
        "onnx_sha256": sha256(paths["onnx"]),
        "dataset_yaml": str(paths["dataset"]),
        "dataset_yaml_sha256": sha256(paths["dataset"]),
        "dataset_report": str(paths["dataset_report"]),
        "dataset_report_sha256": sha256(paths["dataset_report"]),
        "checkpoint_selection_report": str(paths["selection_report"]),
        "checkpoint_selection_report_sha256": sha256(paths["selection_report"]),
        "pytorch_threshold_report": str(paths["threshold_report"]),
        "pytorch_threshold_report_sha256": sha256(paths["threshold_report"]),
        "equivalence_report": str(paths["equivalence_report"]),
        "equivalence_report_sha256": sha256(paths["equivalence_report"]),
        "input_shape_nchw": list(input_shape),
        "output_shapes_nhwc": [list(value.shape) for value in outputs],
        "validation_images": len(images),
        "inference_floor": args.inference_floor,
        "nms_iou": args.nms_iou,
        "preprocess": "D-Robotics letterbox, integer resize, centered RGB padding value 127",
        "matching": "greedy score-ordered same-class box IoU >= 0.50",
        "classes": classes,
        "micro": micro_metrics(selected_rows),
        "all_recall_constraints_met": all(
            bool(row["constraint_met"]) for row in classes.values()
        ),
        "qualification": {
            "thresholds_valid_for": "this floating ONNX and common decoder only",
            "openexplore_int8_hbm": "not_run; thresholds must be revalidated after quantization",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "motion_authorized": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "thresholds": {label: row["threshold"] for label, row in classes.items()},
        "micro": report["micro"],
        "all_recall_constraints_met": report["all_recall_constraints_met"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
