from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image

from sanitation_vision.detectors import decode_drobotics_yolo11_segment
from sanitation_vision.types import Detection
from tools.evaluate_road_obstacle21_candidate import (
    _render_overlay,
    _render_sheet,
    binary_metrics,
    component_match_counts,
)
from tools.evaluate_road_obstacle21_onnx import (
    detections_to_mask,
    percentile,
    sha256_file,
)
from tools.run_s100p_onnx import preprocess


SCHEMA = "road-obstacle21-tiled-inference-experiment/1"


@dataclass(frozen=True)
class InferenceView:
    name: str
    crop_xyxy: tuple[int, int, int, int]

    @property
    def width(self) -> int:
        return self.crop_xyxy[2] - self.crop_xyxy[0]

    @property
    def height(self) -> int:
        return self.crop_xyxy[3] - self.crop_xyxy[1]


def build_inference_views(
    image_width: int,
    image_height: int,
    *,
    overlap_fraction_of_width: float,
) -> tuple[InferenceView, ...]:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not 0.0 <= overlap_fraction_of_width < 0.5:
        raise ValueError("landscape overlap fraction must be in [0,0.5)")
    full = InferenceView("full", (0, 0, image_width, image_height))
    if image_width <= image_height:
        return (full,)
    overlap = int(round(image_width * overlap_fraction_of_width))
    center = image_width // 2
    left_end = min(image_width, center + (overlap + 1) // 2)
    right_start = max(0, center - overlap // 2)
    if left_end <= 0 or right_start >= image_width or right_start >= left_end:
        raise ValueError("invalid horizontal tile geometry")
    return (
        full,
        InferenceView("left", (0, 0, left_end, image_height)),
        InferenceView("right", (right_start, 0, image_width, image_height)),
    )


def translate_detection(detection: Detection, x_offset: int, y_offset: int) -> Detection:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return Detection(
        label=detection.label,
        score=detection.score,
        bbox_xyxy=(x1 + x_offset, y1 + y_offset, x2 + x_offset, y2 + y_offset),
        polygon=tuple(
            (x + x_offset, y + y_offset) for x, y in detection.polygon
        ),
        track_id=detection.track_id,
        dynamic=detection.dynamic,
    )


def _load_and_validate_config(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported tiled inference experiment schema")
    if payload.get("status") != "preregistered_before_result_generation":
        raise ValueError("tiled inference experiment must be preregistered")
    parameters = payload.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("missing tiled inference parameters")
    expected = {
        "full_frame": True,
        "landscape_half_tiles": 2,
        "tile_full_height": True,
        "portrait_additional_tiles": 0,
        "merge": "binary_mask_union",
        "confidence": 0.2,
        "nms_iou": 0.6,
        "mask_threshold": 0.5,
    }
    for key, value in expected.items():
        if parameters.get(key) != value:
            raise ValueError(f"unexpected preregistered parameter: {key}")
    overlap = parameters.get("landscape_overlap_fraction_of_width")
    if overlap != 0.1:
        raise ValueError("landscape overlap must remain preregistered at 0.1")
    usage = payload.get("usage")
    if not isinstance(usage, dict) or not usage:
        raise ValueError("missing experiment usage boundaries")
    if any(value is not False for value in usage.values()):
        raise ValueError("tiled diagnostic cannot claim qualification")
    for key in ("model", "equivalence", "audit_report"):
        artifact = Path(payload[key])
        expected_sha = payload[f"{key}_sha256"]
        if not artifact.is_file() or sha256_file(artifact) != expected_sha:
            raise ValueError(f"configured {key} is missing or changed")
    return payload


def evaluate(config_path: Path, output: Path) -> dict:
    import onnxruntime as ort

    config_path = config_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evaluation output: {output}")
    config = _load_and_validate_config(config_path)
    model_path = Path(config["model"]).resolve()
    equivalence_path = Path(config["equivalence"]).resolve()
    audit_path = Path(config["audit_report"]).resolve()
    parameters = config["parameters"]
    equivalence = json.loads(equivalence_path.read_text(encoding="utf-8"))
    if equivalence.get("passed") is not True or equivalence.get("task") != "segment":
        raise ValueError("split-head ONNX equivalence did not pass")
    if equivalence.get("onnx_sha256") != config["model_sha256"]:
        raise ValueError("equivalence report is bound to another model")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("schema") != "road-obstacle21-audit/1":
        raise ValueError("unsupported RoadObstacle21 audit")
    if audit.get("usage", {}).get("candidate_training_eligible") is not False:
        raise ValueError("RoadObstacle21 validation may not become training data")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError("ONNX must expose one input")
    shape = tuple(inputs[0].shape)
    if shape != tuple(equivalence.get("input_shape", ())):
        raise ValueError("runtime input shape differs from equivalence report")
    if shape != (1, 3, 640, 640):
        raise ValueError(f"preregistered tiled diagnostic requires 1x3x640x640, got {shape}")
    expected_outputs = [
        tuple(item["actual_shape"]) for item in equivalence["split_head_to_onnx"]
    ]
    if [tuple(value.shape) for value in session.get_outputs()] != expected_outputs:
        raise ValueError("ONNX runtime output contract differs from equivalence report")

    totals = np.zeros(4, dtype=np.int64)
    component_totals = Counter()
    model_call_timings: list[float] = []
    frame_timings: list[float] = []
    rows = []
    overlays = []
    view_count_histogram = Counter()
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
        views = build_inference_views(
            image.width,
            image.height,
            overlap_fraction_of_width=parameters["landscape_overlap_fraction_of_width"],
        )
        view_count_histogram[str(len(views))] += 1
        prediction = np.zeros((image.height, image.width), dtype=bool)
        view_rows = []
        frame_started = time.perf_counter()
        for view in views:
            crop = image.crop(view.crop_xyxy)
            tensor = preprocess(crop, width=640, height=640)
            started = time.perf_counter()
            raw_outputs = session.run(None, {inputs[0].name: tensor})
            inference_ms = (time.perf_counter() - started) * 1000.0
            model_call_timings.append(inference_ms)
            local = decode_drobotics_yolo11_segment(
                raw_outputs,
                image_width=crop.width,
                image_height=crop.height,
                class_names=("road_hazard",),
                confidence=parameters["confidence"],
                nms_iou=parameters["nms_iou"],
                mask_threshold=parameters["mask_threshold"],
                input_width=640,
                input_height=640,
            )
            translated = [
                translate_detection(item, view.crop_xyxy[0], view.crop_xyxy[1])
                for item in local
            ]
            prediction |= detections_to_mask(translated, image.width, image.height)
            view_rows.append({
                "name": view.name,
                "crop_xyxy": list(view.crop_xyxy),
                "source_size": [crop.height, crop.width],
                "onnxruntime_cpu_inference_ms": inference_ms,
                "detections": [item.to_dict() for item in translated],
            })
        frame_timings.append((time.perf_counter() - frame_started) * 1000.0)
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
            "views": view_rows,
            "pixel": pixel,
            "components": components,
            "host_total_view_pipeline_ms": frame_timings[-1],
        })
        overlays.append((
            record["id"],
            _render_overlay(
                image_path,
                truth,
                prediction,
                valid,
                f"{record['id']} P={pixel['precision']:.2f} R={pixel['recall']:.2f}",
            ),
        ))

    tp, fp, fn, tn = (int(value) for value in totals)
    truth_components = component_totals["truth_components"]
    report = {
        "schema": "road-obstacle21-preregistered-tiled-onnx-evaluation/1",
        "experiment_config": str(config_path),
        "experiment_config_sha256": sha256_file(config_path),
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "equivalence_report": str(equivalence_path),
        "equivalence_report_sha256": sha256_file(equivalence_path),
        "audit_report": str(audit_path),
        "audit_report_sha256": sha256_file(audit_path),
        "dataset_manifest_sha256": audit["integrity"]["manifest_sha256"],
        "parameters": parameters,
        "images": len(rows),
        "view_count_histogram": dict(view_count_histogram),
        "model_calls": len(model_call_timings),
        "nominal_landscape_compute_multiplier": 3,
        "nominal_landscape_theoretical_gflops": 28.8,
        "pixel_micro": binary_metrics(tp, fp, fn, tn),
        "component_totals": dict(component_totals),
        "component_recall": {
            "touch": component_totals["truth_touched"] / truth_components,
            "iou_0_25": component_totals["truth_recalled_iou_0_25"] / truth_components,
            "iou_0_50": component_totals["truth_recalled_iou_0_50"] / truth_components,
        },
        "host_onnxruntime_cpu_model_call_latency_ms": {
            "mean": statistics.fmean(model_call_timings),
            "median": statistics.median(model_call_timings),
            "p95": percentile(model_call_timings, 0.95),
            "not_s100p_latency": True,
        },
        "host_total_view_pipeline_latency_ms": {
            "mean": statistics.fmean(frame_timings),
            "median": statistics.median(frame_timings),
            "p95": percentile(frame_timings, 0.95),
            "includes_preprocess_decode_and_mask_union": True,
            "not_s100p_latency": True,
        },
        "scope": (
            "Preregistered full-frame plus two overlapping horizontal views using one frozen "
            "640x640 floating split-head ONNX. This opened public validation is diagnostic only. "
            "It is not threshold/model selection, INT8/HBM, target-camera accuracy, redundant-sensor "
            "safety, commercial eligibility, or motion authorization."
        ),
        "threshold_selection_eligible": False,
        "candidate_training_eligible": False,
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "map_collision_safety_authorized": False,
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
        description="Evaluate a preregistered tiled 640x640 ONNX on RoadObstacle21"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.config, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
