from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from sanitation_vision.detectors import decode_drobotics_yolo11
from sanitation_vision.evaluation import evaluate_records
from tools.evaluate_candidate_fixed_thresholds import micro_metrics
from tools.run_s100p_onnx import preprocess
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import IMAGE_SUFFIXES, sha256, yolo_truth


def read_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def validate_bindings(
    *,
    pytorch: Path,
    onnx: Path,
    dataset: Path,
    dataset_report: Path,
    selection_report: Path,
    threshold_report: Path,
    equivalence_report: Path,
) -> tuple[dict, dict, dict]:
    selection = read_object(selection_report)
    thresholds = read_object(threshold_report)
    equivalence = read_object(equivalence_report)
    pytorch_hash = sha256(pytorch)
    onnx_hash = sha256(onnx)
    if (
        selection.get("schema") != "sanitation-candidate-checkpoint-selection/1"
        or selection.get("selection_split") != "val"
        or tuple(selection.get("expected_runtime_classes", ())) != EXPECTED_CLASSES
        or Path(selection.get("selected_model", "")).resolve() != pytorch
        or selection.get("selected_sha256") != pytorch_hash
    ):
        raise ValueError("PyTorch model is not the validation-selected candidate checkpoint")
    if (
        thresholds.get("schema") != "sanitation-candidate-thresholds/1"
        or thresholds.get("selection_split") != "val"
        or thresholds.get("model_sha256") != pytorch_hash
        or tuple(thresholds.get("classes", {})) != EXPECTED_CLASSES
        or thresholds.get("dataset_yaml_sha256") != sha256(dataset)
        or thresholds.get("dataset_report_sha256") != sha256(dataset_report)
        or thresholds.get("checkpoint_selection_report_sha256") != sha256(selection_report)
    ):
        raise ValueError("thresholds are not validation-selected and input-bound")
    if (
        Path(equivalence.get("pytorch", "")).resolve() != pytorch
        or equivalence.get("pytorch_sha256") != pytorch_hash
        or Path(equivalence.get("onnx", "")).resolve() != onnx
        or equivalence.get("onnx_sha256") != onnx_hash
        or equivalence.get("task") != "detect"
        or equivalence.get("passed") is not True
    ):
        raise ValueError("ONNX is not bound to a passing split-head equivalence report")
    return selection, thresholds, equivalence


def evaluate_classes(
    truth: list[dict], predictions: list[dict], thresholds: dict
) -> dict[str, dict]:
    classes: dict[str, dict] = {}
    for label in EXPECTED_CLASSES:
        threshold = float(thresholds["classes"][label]["threshold"])
        result = evaluate_records(
            [row for row in truth if row["label"] == label],
            [
                row for row in predictions
                if row["label"] == label and float(row["score"]) >= threshold
            ],
            iou_threshold=0.50,
        )["per_class"][label]
        reference = thresholds["classes"][label]["validation"]
        classes[label] = {
            "threshold": threshold,
            "minimum_recall": float(thresholds["classes"][label]["minimum_recall"]),
            "pytorch_reference": reference,
            "onnx_runtime": result,
            "count_delta_onnx_minus_pytorch": {
                key: int(result[key]) - int(reference[key]) for key in ("tp", "fp", "fn")
            },
            "metric_delta_onnx_minus_pytorch": {
                key: float(result[key]) - float(reference[key])
                for key in ("precision", "recall", "f1")
            },
            "recall_constraint_met": (
                float(result["recall"])
                >= float(thresholds["classes"][label]["minimum_recall"])
            ),
        }
    return classes


def percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values), q)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a hash-bound D-Robotics split-head float ONNX on validation only; "
            "the public test is never opened"
        )
    )
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--threshold-report", required=True, type=Path)
    parser.add_argument("--equivalence-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    args = parser.parse_args()
    if not 0.0 < args.nms_iou < 1.0:
        raise SystemExit("--nms-iou must be between zero and one")

    paths = {
        name: value.resolve()
        for name, value in {
            "pytorch": args.pytorch,
            "onnx": args.onnx,
            "dataset": args.dataset,
            "dataset_report": args.dataset_report,
            "selection_report": args.selection_report,
            "threshold_report": args.threshold_report,
            "equivalence_report": args.equivalence_report,
        }.items()
    }
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{name} does not exist: {path}")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite ONNX validation report: {output}")
    _, thresholds, equivalence = validate_bindings(**paths)

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(paths["onnx"]), providers=["CPUExecutionProvider"]
    )
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError("split-head ONNX must expose exactly one input")
    input_shape = tuple(inputs[0].shape)
    expected_shape = tuple(equivalence.get("input_shape", ()))
    if input_shape != expected_shape or len(input_shape) != 4 or input_shape[:2] != (1, 3):
        raise ValueError(
            f"ONNX input shape {input_shape} does not match equivalence report {expected_shape}"
        )
    if int(thresholds.get("image_size", -1)) != int(input_shape[2]) or input_shape[2] != input_shape[3]:
        raise ValueError("threshold image size does not match the fixed square ONNX input")

    root = paths["dataset"].parent
    images = sorted(
        path for path in (root / "images" / "val").iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) != int(thresholds.get("validation_images", -1)):
        raise ValueError("validation image count does not match the frozen threshold report")
    truth = yolo_truth(images, root / "labels" / "val")
    inference_floor = float(thresholds["inference_floor"])
    predictions: list[dict] = []
    preprocess_ms: list[float] = []
    inference_ms: list[float] = []
    postprocess_ms: list[float] = []
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        started = time.perf_counter()
        tensor = preprocess(image, width=int(input_shape[3]), height=int(input_shape[2]))
        after_preprocess = time.perf_counter()
        outputs = session.run(None, {inputs[0].name: tensor})
        after_inference = time.perf_counter()
        detections = decode_drobotics_yolo11(
            outputs,
            image_width=image.width,
            image_height=image.height,
            class_names=EXPECTED_CLASSES,
            confidence=inference_floor,
            nms_iou=args.nms_iou,
            input_width=int(input_shape[3]),
            input_height=int(input_shape[2]),
        )
        after_postprocess = time.perf_counter()
        preprocess_ms.append((after_preprocess - started) * 1000.0)
        inference_ms.append((after_inference - after_preprocess) * 1000.0)
        postprocess_ms.append((after_postprocess - after_inference) * 1000.0)
        predictions.extend(
            {"image_id": image_path.name, **detection.to_dict()}
            for detection in detections
        )
        print(f"validation ONNX inference {index}/{len(images)}: {image_path.name}")

    classes = evaluate_classes(truth, predictions, thresholds)
    onnx_rows = {label: row["onnx_runtime"] for label, row in classes.items()}
    reference_rows = {label: row["pytorch_reference"] for label, row in classes.items()}
    exact_count_match = all(
        all(int(row["count_delta_onnx_minus_pytorch"][key]) == 0 for key in ("tp", "fp", "fn"))
        for row in classes.values()
    )
    report = {
        "schema": "sanitation-candidate-onnx-validation/1",
        "split": "val",
        "public_test_evaluated": False,
        "artifacts": {
            name: {
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        },
        "input_shape_nchw": list(input_shape),
        "output_shapes_nhwc": [list(output.shape) for output in outputs],
        "classes": classes,
        "micro": {
            "pytorch_reference": micro_metrics(reference_rows),
            "onnx_runtime": micro_metrics(onnx_rows),
        },
        "exact_reference_count_match": exact_count_match,
        "all_class_recall_constraints_met": all(
            bool(row["recall_constraint_met"]) for row in classes.values()
        ),
        "host_cpu_timing_ms": {
            "preprocess_mean": float(np.mean(preprocess_ms)),
            "inference_mean": float(np.mean(inference_ms)),
            "inference_p99": percentile(inference_ms, 99),
            "postprocess_mean": float(np.mean(postprocess_ms)),
        },
        "qualification": {
            "floating_onnx_validation": "passed" if exact_count_match else "diagnostic_drift",
            "openexplore_int8_hbm": "not_run",
            "s100p_qwen_concurrency": "not_run",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "motion_authorized": False,
        },
        "scope": (
            "Validation-only common-decoder check using the runtime 127-pad letterbox. Host CPU "
            "timing is not S100P/HBM evidence, and this report never authorizes cleaning or motion."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "micro": report["micro"],
        "exact_reference_count_match": report["exact_reference_count_match"],
        "all_class_recall_constraints_met": report["all_class_recall_constraints_met"],
        "host_cpu_timing_ms": report["host_cpu_timing_ms"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
