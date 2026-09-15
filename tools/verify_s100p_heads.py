from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def resolve_image_shape(
    square_size: int, image_height: int | None, image_width: int | None
) -> tuple[int, int]:
    if (image_height is None) != (image_width is None):
        raise ValueError("image-height and image-width must be supplied together")
    height = square_size if image_height is None else image_height
    width = square_size if image_width is None else image_width
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("input dimensions must be positive multiples of 32")
    return height, width


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare(expected: np.ndarray, actual: np.ndarray) -> dict:
    same_shape = expected.shape == actual.shape
    delta = np.abs(expected - actual) if same_shape else np.asarray([np.inf])
    return {
        "expected_shape": list(expected.shape),
        "actual_shape": list(actual.shape),
        "mean_absolute_error": float(delta.mean()),
        "max_absolute_error": float(delta.max()),
        "passed": bool(same_shape and delta.mean() < 1e-4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify D-Robotics split YOLO heads against the source Ultralytics model"
    )
    parser.add_argument("--pytorch", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--export-script", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--image-height", type=int)
    parser.add_argument("--image-width", type=int)
    parser.add_argument("--classes", type=int, default=1)
    parser.add_argument("--reg-channels", type=int, default=64)
    parser.add_argument("--mask-channels", type=int, default=32)
    parser.add_argument("--task", choices=("detect", "segment"), default="detect")
    args = parser.parse_args()
    input_height, input_width = resolve_image_shape(
        args.image_size, args.image_height, args.image_width
    )

    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    pytorch_path = Path(args.pytorch).resolve()
    onnx_path = Path(args.onnx).resolve()
    export_script = Path(args.export_script).resolve()
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    spec = importlib.util.spec_from_file_location("rdk_export_monkey_patch", export_script)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import {export_script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    torch.manual_seed(17)
    tensor = torch.rand(1, 3, input_height, input_width)
    source = YOLO(str(pytorch_path)).model.float().eval().cpu()
    split_model = YOLO(str(pytorch_path)).model.float().eval().cpu()
    module.modelZooOptimizer(split_model.model)
    with torch.inference_mode():
        source_output = source(tensor)[1]
        split_outputs = split_model(tensor)
    if not isinstance(source_output, dict) or not {"boxes", "scores"} <= source_output.keys():
        raise SystemExit("Unexpected Ultralytics output contract; expected boxes/scores dictionary")
    expected_output_count = 6 if args.task == "detect" else 10
    if len(split_outputs) != expected_output_count:
        raise SystemExit(
            f"Expected {expected_output_count} D-Robotics outputs for {args.task}, "
            f"got {len(split_outputs)}"
        )

    original_checks = []
    start = 0
    for scale_index, stride in enumerate((8, 16, 32)):
        height = input_height // stride
        width = input_width // stride
        count = height * width
        cls = source_output["scores"][:, :, start : start + count]
        cls = cls.reshape(1, args.classes, height, width).permute(0, 2, 3, 1).numpy()
        box = source_output["boxes"][:, :, start : start + count]
        box = box.reshape(1, args.reg_channels, height, width).permute(0, 2, 3, 1).numpy()
        stride_outputs = 2 if args.task == "detect" else 3
        offset = stride_outputs * scale_index
        original_checks.append({"scale": scale_index, "head": "class", **compare(cls, split_outputs[offset].numpy())})
        original_checks.append({"scale": scale_index, "head": "box", **compare(box, split_outputs[offset + 1].numpy())})
        if args.task == "segment":
            coefficients = source_output["mask_coefficient"][:, :, start : start + count]
            coefficients = coefficients.reshape(
                1, args.mask_channels, height, width
            ).permute(0, 2, 3, 1).numpy()
            original_checks.append({
                "scale": scale_index,
                "head": "mask_coefficient",
                **compare(coefficients, split_outputs[offset + 2].numpy()),
            })
        start += count
    if args.task == "segment":
        proto = source_output["proto"].permute(0, 2, 3, 1).numpy()
        original_checks.append({
            "scale": "prototype",
            "head": "mask_prototype",
            **compare(proto, split_outputs[-1].numpy()),
        })

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_outputs = session.run(None, {session.get_inputs()[0].name: tensor.numpy()})
    export_checks = [
        {"output": index, **compare(expected.numpy(), actual)}
        for index, (expected, actual) in enumerate(zip(split_outputs, onnx_outputs))
    ]
    output_count_matches = len(split_outputs) == len(onnx_outputs)
    passed = bool(
        output_count_matches
        and all(row["passed"] for row in original_checks)
        and all(row["passed"] for row in export_checks)
    )
    report = {
        "pytorch": str(pytorch_path),
        "pytorch_sha256": sha256(pytorch_path),
        "onnx": str(onnx_path),
        "onnx_sha256": sha256(onnx_path),
        "export_script": str(export_script),
        "export_script_sha256": sha256(export_script),
        "input_shape": [1, 3, input_height, input_width],
        "task": args.task,
        "output_count_matches": output_count_matches,
        "source_to_split_head": original_checks,
        "split_head_to_onnx": export_checks,
        "passed": passed,
        "scope": (
            "This verifies floating-point head layout and export equivalence. It does not verify "
            "OpenExplore quantization, HBM compilation, or S100P runtime accuracy/performance."
        ),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
