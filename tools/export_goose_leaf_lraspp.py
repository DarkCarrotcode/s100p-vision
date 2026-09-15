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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models.segmentation import lraspp_mobilenet_v3_large


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class NormalizedLogits(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model((images - self.mean) / self.std)["out"]


def _preprocess(path: Path, height: int, width: int) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return array[None]


def _leaf_probability(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent[:, 1] / exponent.sum(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export and verify the fixed-shape GOOSE Vegetation/'leaves' LR-ASPP protocol test model"
    )
    parser.add_argument(
        "--experiment", default="output/training/goose_leaf_lraspp_v1/report.json"
    )
    parser.add_argument(
        "--checkpoint",
        help="Checkpoint to export; defaults to training.best_checkpoint in --experiment",
    )
    parser.add_argument(
        "--output", default="models/s100p/sanitation_leaf_coverage_lraspp_384x640.onnx"
    )
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--maximum-logit-error", type=float, default=1e-4)
    args = parser.parse_args()
    if args.samples < 1 or args.opset < 11 or args.maximum_logit_error <= 0:
        raise ValueError("samples/opset/error bound are invalid")

    experiment_path = Path(args.experiment).resolve()
    output = Path(args.output).resolve()
    report_path = output.with_suffix(output.suffix + ".verification.json")
    if output.exists() or report_path.exists():
        raise FileExistsError("refusing to overwrite ONNX or verification report")
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    semantic_role = experiment.get("semantic_role", "leaf")
    if semantic_role not in {"leaf", "traversable_surface"}:
        raise ValueError(f"unsupported semantic role: {semantic_role}")
    raw_checkpoint = args.checkpoint or experiment.get("training", {}).get("best_checkpoint")
    if not raw_checkpoint:
        raise ValueError("experiment does not identify training.best_checkpoint; pass --checkpoint")
    checkpoint_path = Path(raw_checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = experiment_path.parent / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    shape = experiment["input_shape_nchw"]
    if len(shape) != 4 or shape[:2] != [1, 3]:
        raise ValueError(f"unsupported experiment input shape: {shape}")
    height, width = int(shape[2]), int(shape[3])
    threshold = float(experiment["selected_threshold"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    lock_path = Path(experiment["dataset"]["lock"])
    if not lock_path.is_absolute():
        lock_path = experiment_path.parent / lock_path
    lock_path = lock_path.resolve()
    expected_lock_sha256 = experiment["dataset"].get("lock_sha256")
    if expected_lock_sha256 and _sha256(lock_path) != expected_lock_sha256:
        raise ValueError("dataset lock SHA-256 differs from the experiment report")
    data_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for split in ("train", "validation"):
        key = f"{split}_fingerprint"
        if checkpoint.get(key) != data_lock.get(key):
            raise ValueError(f"checkpoint {split} fingerprint differs from the data lock")
    model = lraspp_mobilenet_v3_large(
        weights=None, weights_backbone=None, num_classes=2
    )
    model.load_state_dict(checkpoint["model"])
    wrapped = NormalizedLogits(model).eval()
    dummy = torch.zeros((1, 3, height, width), dtype=torch.float32)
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
            output_names=["surface_logits" if semantic_role == "traversable_surface" else "leaf_logits"],
            dynamic_axes=None,
            dynamo=False,
        )
    # The legacy exporter may restore the wrapper's pre-export train/eval
    # state recursively. Lock it again before numerical comparison so both
    # paths use frozen BatchNorm statistics.
    wrapped.eval()

    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()
    output_meta = session.get_outputs()
    if len(input_meta) != 1 or input_meta[0].shape != [1, 3, height, width]:
        raise ValueError(f"unexpected ONNX input contract: {[item.shape for item in input_meta]}")
    if len(output_meta) != 1 or output_meta[0].shape != [1, 2, height, width]:
        raise ValueError(f"unexpected ONNX output contract: {[item.shape for item in output_meta]}")

    lock = json.loads(Path(experiment["dataset"]["lock"]).read_text(encoding="utf-8"))
    validation_sources = list(lock["validation"])
    holdout_sources = list(lock.get("holdout", []))
    sources = validation_sources + holdout_sources
    sample_indices = np.linspace(
        0, len(sources) - 1, min(args.samples, len(sources)), dtype=int
    ).tolist()
    rows = []
    maximum_error = 0.0
    maximum_probability_error = 0.0
    total_disagreement = 0
    total_pixels = 0
    with torch.no_grad():
        for index in sample_indices:
            source = sources[index]
            array = _preprocess(Path(source["image"]), height, width)
            pytorch = wrapped(torch.from_numpy(array)).numpy()
            runtime = session.run([output_meta[0].name], {input_meta[0].name: array})[0]
            logit_error = float(np.max(np.abs(pytorch - runtime)))
            pytorch_probability = _leaf_probability(pytorch)
            runtime_probability = _leaf_probability(runtime)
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
            maximum_error = max(maximum_error, logit_error)
            maximum_probability_error = max(
                maximum_probability_error, probability_error
            )
            total_disagreement += disagreement
            total_pixels += pixels
            rows.append(
                {
                    "image": source["image"],
                    "image_sha256": source["image_sha256"],
                    "max_abs_logit_error": logit_error,
                    "max_abs_leaf_probability_error": probability_error,
                    "threshold_disagreement_pixels": disagreement,
                    "pixels": pixels,
                }
            )
    passed = maximum_error <= args.maximum_logit_error
    report = {
        "schema": (
            "goose-traversable-surface-lraspp-onnx-verification/1"
            if semantic_role == "traversable_surface"
            else "goose-leaf-lraspp-onnx-verification/1"
        ),
        "semantic_role": semantic_role,
        "evidence_scope": "public_model_export",
        "passed": passed,
        "source_experiment": str(experiment_path),
        "source_experiment_sha256": _sha256(experiment_path),
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": _sha256(checkpoint_path),
        "onnx": str(output),
        "onnx_sha256": _sha256(output),
        "onnx_bytes": output.stat().st_size,
        "opset": args.opset,
        "input": {
            "name": input_meta[0].name,
            "shape": input_meta[0].shape,
            "type": input_meta[0].type,
            "semantics": "RGB float32 NCHW in [0,1]; ImageNet mean/std are embedded in the graph",
        },
        "output": {
            "name": output_meta[0].name,
            "shape": output_meta[0].shape,
            "type": output_meta[0].type,
            "semantics": (
                "nontraversable/traversable logits; softmax channel 1 and frozen threshold"
                if semantic_role == "traversable_surface"
                else "background/leaf logits; softmax channel 1 and frozen threshold"
            ),
        },
        "frozen_threshold": threshold,
        "frozen_leaf_threshold": threshold if semantic_role == "leaf" else None,
        "verification": {
            "samples": len(rows),
            "available_validation_selection_images": len(validation_sources),
            "available_holdout_images": len(holdout_sources),
            "maximum_allowed_abs_logit_error": args.maximum_logit_error,
            "maximum_abs_logit_error": maximum_error,
            "maximum_abs_leaf_probability_error": maximum_probability_error,
            "threshold_disagreement_pixels": total_disagreement,
            "threshold_disagreement_fraction": total_disagreement / total_pixels,
            "rows": rows,
        },
        "operators": dict(sorted(Counter(node.op_type for node in graph.graph.node).items())),
        "limitations": [
            "ONNX Runtime equivalence does not prove OpenExplore operator support or INT8 accuracy.",
            "The graph has not been compiled to HBM or measured on S100P.",
            "The source experiment uses public GOOSE imagery, not target-vehicle acceptance evidence."
        ],
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
