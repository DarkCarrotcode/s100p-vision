from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.detectors import decode_drobotics_yolo11_segment
from tools.evaluate_road_obstacle21_candidate import (
    _render_overlay,
    _render_sheet,
    binary_metrics,
    component_match_counts,
)
from tools.run_s100p_onnx import preprocess


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detections_to_mask(detections, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for detection in detections:
        if detection.label != "road_hazard":
            raise ValueError(f"unexpected ONNX detection label: {detection.label}")
        if len(detection.polygon) < 3:
            continue
        points = np.rint(np.asarray(detection.polygon)).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = int(round(fraction * (len(ordered) - 1)))
    return ordered[index]


def evaluate(
    model_path: Path,
    equivalence_path: Path,
    audit_path: Path,
    output: Path,
    *,
    confidence: float,
    nms_iou: float,
) -> dict:
    import onnxruntime as ort

    model_path = model_path.resolve()
    equivalence_path = equivalence_path.resolve()
    audit_path = audit_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output}")
    equivalence = json.loads(equivalence_path.read_text(encoding="utf-8"))
    if equivalence.get("passed") is not True or equivalence.get("task") != "segment":
        raise ValueError("ONNX split-head equivalence did not pass")
    if equivalence.get("onnx_sha256") != sha256_file(model_path):
        raise ValueError("ONNX differs from equivalence report")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("schema") != "road-obstacle21-audit/1":
        raise ValueError("unsupported RoadObstacle21 audit")
    usage = audit.get("usage", {})
    if usage.get("candidate_training_eligible") is not False:
        raise ValueError("RoadObstacle21 validation may not become training data")
    if usage.get("motion_authorized") is not False:
        raise ValueError("RoadObstacle21 diagnostic may not authorize motion")
    if not 0.0 < confidence < 1.0 or not 0.0 < nms_iou < 1.0:
        raise ValueError("confidence and NMS IoU must be in (0,1)")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError("ONNX must expose one input")
    shape = tuple(inputs[0].shape)
    if shape != tuple(equivalence.get("input_shape", ())):
        raise ValueError("runtime input shape differs from equivalence report")
    if len(shape) != 4 or shape[:2] != (1, 3):
        raise ValueError(f"invalid ONNX input shape: {shape}")
    input_height, input_width = int(shape[2]), int(shape[3])
    expected_outputs = [tuple(item["actual_shape"]) for item in equivalence["split_head_to_onnx"]]
    runtime_outputs = [tuple(value.shape) for value in session.get_outputs()]
    if runtime_outputs != expected_outputs:
        raise ValueError("ONNX runtime output contract differs from equivalence report")

    totals = np.zeros(4, dtype=np.int64)
    component_totals = Counter()
    rows = []
    timings = []
    overlays = []
    for record in audit["records"]:
        image_path = Path(record["image_path"])
        label_path = Path(record["label_path"])
        if sha256_file(image_path) != record["image_sha256"]:
            raise ValueError(f"image changed: {record['id']}")
        if sha256_file(label_path) != record["label_sha256"]:
            raise ValueError(f"label changed: {record['id']}")
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        with Image.open(label_path) as handle:
            label = np.asarray(handle)
        tensor = preprocess(image, width=input_width, height=input_height)
        started = time.perf_counter()
        raw_outputs = session.run(None, {inputs[0].name: tensor})
        timings.append((time.perf_counter() - started) * 1000.0)
        detections = decode_drobotics_yolo11_segment(
            raw_outputs,
            image_width=image.width,
            image_height=image.height,
            class_names=("road_hazard",),
            confidence=confidence,
            nms_iou=nms_iou,
            input_width=input_width,
            input_height=input_height,
        )
        prediction = detections_to_mask(detections, image.width, image.height)
        truth = label == 1
        valid = label != 255
        prediction &= valid
        tp = int(np.count_nonzero(truth & prediction))
        fp = int(np.count_nonzero(~truth & prediction & valid))
        fn = int(np.count_nonzero(truth & ~prediction))
        tn = int(np.count_nonzero(~truth & ~prediction & valid))
        totals += (tp, fp, fn, tn)
        components = component_match_counts(truth, prediction)
        for key in (
            "truth_components",
            "predicted_components",
            "truth_recalled_iou_0_25",
            "truth_recalled_iou_0_50",
            "truth_touched",
            "predicted_components_touching_truth",
            "predicted_components_without_truth_overlap",
        ):
            component_totals[key] += components[key]
        pixel = binary_metrics(tp, fp, fn, tn)
        rows.append({
            "id": record["id"],
            "image_path": str(image_path.resolve()),
            "truth_obstacle_pixels": int(np.count_nonzero(truth)),
            "predicted_obstacle_pixels_in_roi": int(np.count_nonzero(prediction)),
            "detections": [item.to_dict() for item in detections],
            "pixel": pixel,
            "components": components,
            "onnxruntime_cpu_inference_ms": timings[-1],
        })
        overlays.append((
            record["id"],
            _render_overlay(
                image_path, truth, prediction, valid,
                f"{record['id']} P={pixel['precision']:.2f} R={pixel['recall']:.2f}",
            ),
        ))
    tp, fp, fn, tn = (int(value) for value in totals)
    truth_components = component_totals["truth_components"]
    report = {
        "schema": "road-obstacle21-fixed-split-head-onnx-evaluation/1",
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "equivalence_report": str(equivalence_path),
        "equivalence_report_sha256": sha256_file(equivalence_path),
        "audit_report": str(audit_path),
        "audit_report_sha256": sha256_file(audit_path),
        "dataset_manifest_sha256": audit["integrity"]["manifest_sha256"],
        "parameters": {
            "fixed_input_shape_nchw": list(shape),
            "confidence": confidence,
            "nms_iou": nms_iou,
            "mask_threshold": 0.5,
            "runtime": "onnxruntime-cpu",
            "common_runtime_decoder": "decode_drobotics_yolo11_segment",
        },
        "images": len(rows),
        "pixel_micro": binary_metrics(tp, fp, fn, tn),
        "component_totals": dict(component_totals),
        "component_recall": {
            "touch": component_totals["truth_touched"] / truth_components,
            "iou_0_25": component_totals["truth_recalled_iou_0_25"] / truth_components,
            "iou_0_50": component_totals["truth_recalled_iou_0_50"] / truth_components,
        },
        "host_onnxruntime_cpu_latency_ms": {
            "mean": statistics.fmean(timings),
            "median": statistics.median(timings),
            "p95": percentile(timings, 0.95),
            "not_s100p_latency": True,
        },
        "scope": (
            f"Fixed 1x3x{input_height}x{input_width} floating split-head ONNX and common deployment decoder diagnostic. "
            "It is not INT8/HBM, S100P performance, commercial eligibility, target-camera accuracy, "
            "depth safety, or motion authorization. Threshold remains frozen from LostAndFound validation."
        ),
        "threshold_selection_eligible": False,
        "candidate_training_eligible": False,
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
        "per_image": rows,
        "artifacts": {"overlay_sheet": "review/overlay_sheet.jpg"},
    }
    output.mkdir(parents=True)
    _render_sheet(overlays, output / "review" / "overlay_sheet.jpg")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a fixed D-Robotics split-head ONNX on RoadObstacle21"
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--equivalence", required=True, type=Path)
    parser.add_argument("--audit-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--confidence", required=True, type=float)
    parser.add_argument("--nms-iou", type=float, default=0.6)
    args = parser.parse_args()
    report = evaluate(
        args.model,
        args.equivalence,
        args.audit_report,
        args.output,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
