from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path


def parse_image_size(values: list[int]) -> tuple[int, int]:
    if len(values) != 2:
        raise ValueError("image-size requires HEIGHT WIDTH")
    height, width = values
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("image-size dimensions must be positive multiples of 32")
    return height, width


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_vendor_export_module(path: Path):
    spec = importlib.util.spec_from_file_location("rdk_export_monkey_patch", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import D-Robotics export script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "modelZooOptimizer"):
        raise RuntimeError("D-Robotics export script has no modelZooOptimizer")
    return module


@contextmanager
def staged_model_path(source: Path, output_directory: Path):
    """Stage a weight beside its one-off export without leaving a duplicate ONNX.

    Ultralytics writes exports next to the loaded weight.  A same-volume hard
    link avoids copying the checkpoint and lets the completed ONNX be moved to
    its final name.  The copy fallback keeps the helper usable on filesystems
    that do not support hard links.
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".split-head-export-", dir=output_directory) as directory:
        staged = Path(directory) / "source.pt"
        try:
            os.link(source, staged)
        except OSError:
            shutil.copy2(source, staged)
        yield staged


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export an Ultralytics model with the official D-Robotics "
            "split-head monkey patch and a fixed rectangular input"
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--export-script", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report")
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), required=True)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image_size = parse_image_size(args.image_size)
    model_path = Path(args.model).resolve()
    export_script = Path(args.export_script).resolve()
    output_path = Path(args.output).resolve()
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("output must end in .onnx")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Install training extras first: pip install -e .[train]") from error

    vendor = load_vendor_export_module(export_script)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with staged_model_path(model_path, output_path.parent) as staged_model:
        model = YOLO(str(staged_model))
        vendor.modelZooOptimizer(model.model.model)
        exported = Path(
            model.export(
                format="onnx",
                imgsz=image_size,
                opset=args.opset,
                dynamic=False,
                simplify=False,
                batch=1,
                device=args.device,
            )
        ).resolve()
        shutil.move(str(exported), str(output_path))

    report = {
        "source_model": str(model_path),
        "source_model_sha256": sha256(model_path),
        "vendor_export_script": str(export_script),
        "vendor_export_script_sha256": sha256(export_script),
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "input_shape": [1, 3, image_size[0], image_size[1]],
        "opset": args.opset,
        "export_device": args.device,
        "simplify": False,
        "dynamic": False,
        "scope": (
            "Floating-point D-Robotics split-head ONNX export only; this is not an "
            "OpenExplore quantization, HBM compilation, accuracy, or latency result."
        ),
    }
    report_path = (
        Path(args.report).resolve()
        if args.report
        else output_path.with_suffix(".export_report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
