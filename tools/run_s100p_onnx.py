from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.detectors import (
    decode_drobotics_yolo11,
    decode_drobotics_yolo11_segment,
    letterbox_parameters,
)


def parse_class_thresholds(values: list[str], class_names: tuple[str, ...]) -> dict[str, float]:
    allowed = set(class_names)
    thresholds: dict[str, float] = {}
    for raw in values:
        name, separator, text = raw.partition("=")
        if not separator or not name or name not in allowed:
            raise ValueError(
                f"class threshold must be NAME=VALUE for one of {class_names}, got {raw!r}"
            )
        if name in thresholds:
            raise ValueError(f"duplicate class threshold: {name}")
        try:
            threshold = float(text)
        except ValueError as error:
            raise ValueError(f"invalid class threshold: {raw!r}") from error
        if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
            raise ValueError("class thresholds must be finite and between zero and one")
        thresholds[name] = threshold
    return thresholds


def preprocess(image: Image.Image, width: int = 640, height: int = 640) -> np.ndarray:
    image = image.convert("RGB")
    scale, shift_x, shift_y = letterbox_parameters(image.width, image.height, width, height)
    resized = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (127, 127, 127))
    canvas.paste(resized, (shift_x, shift_y))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return array.transpose(2, 0, 1)[None, ...]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an S100P-layout float ONNX and common decoder")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--confidence", type=float, default=0.11)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--class-name", action="append", default=[])
    parser.add_argument(
        "--class-threshold", action="append", default=[], metavar="NAME=VALUE",
        help="Optional per-class threshold; unspecified classes use --confidence",
    )
    parser.add_argument("--task", choices=("detect", "segment"), default="detect")
    args = parser.parse_args()

    import onnxruntime as ort

    image_path = Path(args.image).resolve()
    image = Image.open(image_path).convert("RGB")
    session = ort.InferenceSession(str(Path(args.model).resolve()), providers=["CPUExecutionProvider"])
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError("S100P-layout float ONNX must expose exactly one input")
    input_shape = tuple(inputs[0].shape)
    if (
        len(input_shape) != 4
        or input_shape[:2] != (1, 3)
        or not all(isinstance(value, int) and value > 0 for value in input_shape)
    ):
        raise ValueError(f"S100P-layout ONNX requires a fixed positive NCHW input, got {input_shape}")
    input_height, input_width = int(input_shape[2]), int(input_shape[3])
    tensor = preprocess(image, width=input_width, height=input_height)
    started = time.perf_counter()
    outputs = session.run(None, {session.get_inputs()[0].name: tensor})
    inference_ms = (time.perf_counter() - started) * 1000.0
    decoder = decode_drobotics_yolo11 if args.task == "detect" else decode_drobotics_yolo11_segment
    default_names = ("litter",) if args.task == "detect" else ("leaf",)
    class_names = tuple(args.class_name) or default_names
    class_thresholds = parse_class_thresholds(args.class_threshold, class_names)
    effective_thresholds = {
        name: class_thresholds.get(name, args.confidence) for name in class_names
    }
    decoder_confidence_floor = min(effective_thresholds.values())
    detections = decoder(
        outputs,
        image_width=image.width,
        image_height=image.height,
        class_names=class_names,
        confidence=decoder_confidence_floor,
        nms_iou=args.nms_iou,
        input_width=input_width,
        input_height=input_height,
    )
    detections = [
        detection for detection in detections
        if detection.score >= effective_thresholds[detection.label]
    ]

    rendered = image.copy()
    draw = ImageDraw.Draw(rendered)
    for detection in detections:
        if detection.polygon:
            draw.polygon(detection.polygon, fill=(30, 210, 70), outline=(0, 120, 30))
        draw.rectangle(detection.bbox_xyxy, outline=(0, 90, 255), width=3)
        x1, y1, _, _ = detection.bbox_xyxy
        draw.text((x1 + 2, max(0, y1 - 14)), f"{detection.label} {detection.score:.2f}", fill=(0, 40, 220))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output)
    report = {
        "model": str(Path(args.model).resolve()),
        "image": str(image_path),
        "rendered": str(output),
        "input_shape": list(tensor.shape),
        "output_shapes": [list(value.shape) for value in outputs],
        "confidence": args.confidence,
        "decoder_confidence_floor": decoder_confidence_floor,
        "class_thresholds": effective_thresholds,
        "nms_iou": args.nms_iou,
        "task": args.task,
        "onnxruntime_cpu_inference_ms": inference_ms,
        "detections": [detection.to_dict() for detection in detections],
        "scope": "Float ONNX smoke test; not an HBM/S100P benchmark.",
    }
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
