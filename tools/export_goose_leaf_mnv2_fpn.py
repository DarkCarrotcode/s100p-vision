#!/usr/bin/env python3
"""Export the fixed-shape MobileNetV2/FPN leaf candidate and prove ORT equivalence."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".torch_cache"))
if str(PROJECT_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import numpy as np
from PIL import Image
import torch

from leaf_mnv2_fpn_model import LeafLogitsExport, LeafMobileNetV2FPN


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess(path: Path, height: int, width: int) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
    return (np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None]


def foreground_probability(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent[:, 1] / exponent.sum(axis=1)


def resolve_report_path(raw: str, report_dir: Path) -> Path:
    path = Path(raw)
    return (path if path.is_absolute() else report_dir / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and verify the quantization-friendly GOOSE leaf MobileNetV2/FPN model"
    )
    parser.add_argument(
        "--experiment",
        default="output/training/goose_leaf_mnv2_fpn_ptq_v1/report.json",
    )
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--output",
        default="models/s100p/sanitation_leaf_coverage_mnv2_fpn_384x640.onnx",
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--maximum-logit-error", type=float, default=1e-4)
    parser.add_argument("--maximum-probability-error", type=float, default=1e-5)
    args = parser.parse_args()
    if (
        args.samples < 1
        or args.opset < 11
        or args.maximum_logit_error <= 0
        or args.maximum_probability_error <= 0
    ):
        raise ValueError("samples/opset/error bounds are invalid")

    experiment_path = Path(args.experiment).resolve()
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    if experiment.get("schema") != "goose-leaf-mnv2-fpn-experiment/1.0":
        raise ValueError("unexpected experiment schema")
    output = Path(args.output).resolve()
    verification_path = output.with_suffix(output.suffix + ".verification.json")
    if output.exists() or verification_path.exists():
        raise FileExistsError("refusing to overwrite ONNX or verification report")

    raw_checkpoint = args.checkpoint or experiment["training"]["best_checkpoint"]
    checkpoint_path = resolve_report_path(raw_checkpoint, experiment_path.parent)
    if sha256_file(checkpoint_path) != experiment["training"]["best_checkpoint_sha256"]:
        raise ValueError("checkpoint SHA-256 differs from the experiment report")
    lock_path = resolve_report_path(experiment["dataset"]["lock"], experiment_path.parent)
    if sha256_file(lock_path) != experiment["dataset"]["lock_sha256"]:
        raise ValueError("dataset lock SHA-256 differs from the experiment report")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # The training checkpoint deliberately seals only the partitions that can
    # influence optimization/model selection.  Holdout identity remains bound
    # through the immutable dataset lock and experiment report below.
    for split in ("train", "validation"):
        fingerprint = experiment["dataset"].get(f"{split}_fingerprint")
        if fingerprint and checkpoint.get(f"{split}_fingerprint") != fingerprint:
            raise ValueError(f"checkpoint {split} fingerprint differs from report")
    if lock.get("holdout_fingerprint") != experiment["dataset"].get(
        "holdout_fingerprint"
    ):
        raise ValueError("holdout fingerprint differs between report and dataset lock")

    shape = [int(value) for value in experiment["input_shape_nchw"]]
    if len(shape) != 4 or shape[:2] != [1, 3] or shape[0] != 1:
        raise ValueError(f"unsupported input shape: {shape}")
    height, width = shape[2:]
    threshold = float(experiment["selected_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("frozen threshold is invalid")

    model = LeafMobileNetV2FPN(pretrained_backbone=False)
    model.load_state_dict(checkpoint["model"])
    wrapped = LeafLogitsExport(model).eval()
    dummy = torch.zeros(shape, dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            dummy,
            output,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["leaf_logits"],
            dynamic_axes=None,
            dynamo=False,
        )
    wrapped.eval()

    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()
    output_meta = session.get_outputs()
    if len(input_meta) != 1 or input_meta[0].shape != shape:
        raise ValueError(f"unexpected ONNX input contract: {[item.shape for item in input_meta]}")
    expected_output = [1, 2, height, width]
    if len(output_meta) != 1 or output_meta[0].shape != expected_output:
        raise ValueError(f"unexpected ONNX output contract: {[item.shape for item in output_meta]}")

    sources = list(lock["validation"]) + list(lock.get("holdout", []))
    if not sources:
        raise ValueError("dataset lock has no validation/holdout images")
    sample_indices = np.linspace(
        0, len(sources) - 1, min(args.samples, len(sources)), dtype=int
    ).tolist()
    rows: list[dict[str, object]] = []
    maximum_logit_error = 0.0
    maximum_probability_error = 0.0
    total_disagreement = 0
    total_pixels = 0
    with torch.no_grad():
        for index in sample_indices:
            source = sources[index]
            image_path = Path(source["image"]).resolve()
            if sha256_file(image_path) != source["image_sha256"]:
                raise ValueError(f"frozen image changed: {image_path}")
            array = preprocess(image_path, height, width)
            pytorch_logits = wrapped(torch.from_numpy(array)).numpy()
            runtime_logits = session.run(
                [output_meta[0].name], {input_meta[0].name: array}
            )[0]
            logit_error = float(np.max(np.abs(pytorch_logits - runtime_logits)))
            pytorch_probability = foreground_probability(pytorch_logits)
            runtime_probability = foreground_probability(runtime_logits)
            probability_error = float(
                np.max(np.abs(pytorch_probability - runtime_probability))
            )
            disagreement = int(
                np.count_nonzero(
                    (pytorch_probability >= threshold)
                    != (runtime_probability >= threshold)
                )
            )
            pixels = int(pytorch_probability.size)
            maximum_logit_error = max(maximum_logit_error, logit_error)
            maximum_probability_error = max(
                maximum_probability_error, probability_error
            )
            total_disagreement += disagreement
            total_pixels += pixels
            rows.append(
                {
                    "image": str(image_path),
                    "image_sha256": source["image_sha256"],
                    "max_abs_logit_error": logit_error,
                    "max_abs_leaf_probability_error": probability_error,
                    "threshold_disagreement_pixels": disagreement,
                    "pixels": pixels,
                }
            )

    passed = (
        maximum_logit_error <= args.maximum_logit_error
        and maximum_probability_error <= args.maximum_probability_error
        and total_disagreement == 0
    )
    report = {
        "schema": "goose-leaf-mnv2-fpn-onnx-verification/1",
        "evidence_scope": "public_model_export",
        "passed": passed,
        "source_experiment": str(experiment_path),
        "source_experiment_sha256": sha256_file(experiment_path),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "dataset_lock": str(lock_path),
        "dataset_lock_sha256": sha256_file(lock_path),
        "onnx": str(output),
        "onnx_sha256": sha256_file(output),
        "onnx_bytes": output.stat().st_size,
        "opset": args.opset,
        "input": {
            "name": input_meta[0].name,
            "shape": input_meta[0].shape,
            "type": input_meta[0].type,
            "semantics": "RGB float32 NCHW in [0,1]; ImageNet mean/std embedded",
        },
        "output": {
            "name": output_meta[0].name,
            "shape": output_meta[0].shape,
            "type": output_meta[0].type,
            "semantics": "background/leaf logits; softmax channel 1 and frozen threshold",
        },
        "frozen_leaf_threshold": threshold,
        "verification": {
            "samples": len(rows),
            "maximum_allowed_abs_logit_error": args.maximum_logit_error,
            "maximum_allowed_abs_leaf_probability_error": args.maximum_probability_error,
            "maximum_abs_logit_error": maximum_logit_error,
            "maximum_abs_leaf_probability_error": maximum_probability_error,
            "threshold_disagreement_pixels": total_disagreement,
            "threshold_disagreement_fraction": total_disagreement / total_pixels,
            "rows": rows,
        },
        "operators": dict(
            sorted(Counter(node.op_type for node in graph.graph.node).items())
        ),
        "limitations": [
            "ONNX Runtime equivalence does not prove OpenExplorer support or INT8 accuracy.",
            "This uses public GOOSE data and is not target-vehicle acceptance evidence.",
            "The model is not enabled in annotation, mapping, planning, or production.",
        ],
    }
    verification_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
