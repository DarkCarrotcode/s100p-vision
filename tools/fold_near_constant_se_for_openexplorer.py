#!/usr/bin/env python3
"""Fold one numerically dead squeeze-excitation branch for OpenExplorer.

Some trained MobileNetV3 checkpoints contain an SE branch whose two convolution
weights and biases are all near zero.  Its HardSigmoid gate is therefore nearly
the constant 0.5, but the extremely small weights can overflow the target bias
requantization calculation.  This tool performs a narrowly-scoped graph rewrite
and proves the resulting fixed-shape ONNX against the original on frozen images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    normalized = value.replace("\\", "/")
    if len(normalized) > 2 and normalized[1:3] == ":/":
        mounted = Path(f"/mnt/{normalized[0].lower()}/{normalized[3:]}")
        if mounted.is_file():
            return mounted
    raise FileNotFoundError(value)


def prune_dead_graph(model: onnx.ModelProto) -> None:
    needed = {value.name for value in model.graph.output}
    kept: list[onnx.NodeProto] = []
    for node in reversed(model.graph.node):
        if any(output in needed for output in node.output):
            kept.append(node)
            needed.update(value for value in node.input if value)
    kept.reverse()
    del model.graph.node[:]
    model.graph.node.extend(kept)
    required_initializers = {name for node in kept for name in node.input}
    initializers = [
        value for value in model.graph.initializer if value.name in required_initializers
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)


def rewrite(
    model: onnx.ModelProto,
    *,
    prefix: str,
    maximum_parameter_abs: float,
) -> dict[str, object]:
    nodes = {node.name: node for node in model.graph.node}
    initializers = {
        value.name: numpy_helper.to_array(value) for value in model.graph.initializer
    }
    names = {
        "fc1": f"{prefix}/fc1/Conv",
        "relu": f"{prefix}/activation/Relu",
        "fc2": f"{prefix}/fc2/Conv",
        "gate": f"{prefix}/scale_activation/HardSigmoid",
        "mul": f"{prefix}/Mul",
    }
    if any(name not in nodes for name in names.values()):
        missing = [name for name in names.values() if name not in nodes]
        raise ValueError(f"expected SE subgraph nodes are missing: {missing}")
    fc1, relu, fc2, gate, mul = (nodes[names[key]] for key in names)
    if (
        relu.input[0] != fc1.output[0]
        or fc2.input[0] != relu.output[0]
        or gate.input[0] != fc2.output[0]
        or mul.input[0] != gate.output[0]
    ):
        raise ValueError("SE subgraph topology does not match the audited pattern")
    if len(fc1.input) != 3 or len(fc2.input) != 3:
        raise ValueError("SE convolutions must have weight and bias inputs")
    required = (fc1.input[1], fc1.input[2], fc2.input[1], fc2.input[2])
    if any(name not in initializers for name in required):
        raise ValueError("one or more SE initializers are missing")
    near_zero_arrays = {
        fc1.input[1]: initializers[fc1.input[1]],
        fc1.input[2]: initializers[fc1.input[2]],
        fc2.input[1]: initializers[fc2.input[1]],
    }
    parameter_maxima = {
        name: float(np.max(np.abs(value)))
        for name, value in near_zero_arrays.items()
    }
    if max(parameter_maxima.values()) > maximum_parameter_abs:
        raise ValueError(
            f"SE parameters are not near zero: {parameter_maxima} exceeds "
            f"{maximum_parameter_abs}"
        )
    fc2_weight = initializers[fc2.input[1]]
    fc2_bias = initializers[fc2.input[2]]
    if fc2_weight.ndim != 4 or fc2_weight.shape[2:] != (1, 1):
        raise ValueError("SE fc2 weight does not have the expected OI11 shape")
    channels = int(fc2_weight.shape[0])
    if fc2_bias.shape != (channels,):
        raise ValueError("SE fc2 bias shape does not match its output channels")
    attributes = {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in gate.attribute}
    alpha = float(attributes.get("alpha", 0.2))
    beta = float(attributes.get("beta", 0.5))
    constant_name = f"{prefix}/folded_constant_gate"
    if constant_name in initializers:
        raise ValueError(f"initializer already exists: {constant_name}")
    constant = np.clip(alpha * fc2_bias + beta, 0.0, 1.0).astype(np.float32)
    constant = constant.reshape(1, channels, 1, 1)
    model.graph.initializer.append(numpy_helper.from_array(constant, constant_name))
    mul.input[0] = constant_name
    prune_dead_graph(model)
    onnx.checker.check_model(model)
    return {
        "prefix": prefix,
        "channels": channels,
        "hard_sigmoid_alpha": alpha,
        "hard_sigmoid_beta": beta,
        "folded_gate_min": float(constant.min()),
        "folded_gate_max": float(constant.max()),
        "fc2_bias_max_abs": float(np.max(np.abs(fc2_bias))),
        "maximum_parameter_abs_allowed": maximum_parameter_abs,
        "parameter_max_abs": parameter_maxima,
        "removed_nodes": list(names.values())[:-1],
        "retained_mul": names["mul"],
        "constant_initializer": constant_name,
    }


def softmax_leaf(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent[:, 1] / exponent.sum(axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument(
        "--prefix",
        default="/model/backbone/backbone.4/block/block.2",
    )
    parser.add_argument("--maximum-parameter-abs", type=float, default=1e-6)
    parser.add_argument("--maximum-logit-error", type=float, default=1e-4)
    parser.add_argument("--maximum-probability-error", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("output and report must not already exist")
    source_hash = sha256(args.source)
    verification_hash = sha256(args.verification)
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    if verification.get("onnx_sha256") != source_hash or verification.get("passed") is not True:
        raise ValueError("source ONNX is not bound to the passed verification report")
    model = onnx.load(args.source)
    rewrite_details = rewrite(
        model,
        prefix=args.prefix,
        maximum_parameter_abs=args.maximum_parameter_abs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)

    original_session = ort.InferenceSession(
        str(args.source), providers=["CPUExecutionProvider"]
    )
    rewritten_session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
    input_meta = original_session.get_inputs()[0]
    if input_meta.shape != [1, 3, 384, 640]:
        raise ValueError(f"unexpected source input shape: {input_meta.shape}")
    if rewritten_session.get_inputs()[0].shape != input_meta.shape:
        raise ValueError("rewritten model input shape changed")
    frozen_threshold = float(verification["frozen_leaf_threshold"])
    rows: list[dict[str, object]] = []
    maximum_logit_error = 0.0
    maximum_probability_error = 0.0
    disagreement_pixels = 0
    for source_row in verification["verification"]["rows"]:
        image_path = local_path(str(source_row["image"]))
        if sha256(image_path) != source_row["image_sha256"]:
            raise ValueError(f"verification image hash mismatch: {image_path}")
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot decode {image_path}")
        resized = cv2.resize(bgr, (640, 384), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(
            resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        tensor *= np.float32(1.0 / 255.0)
        original = original_session.run(None, {input_meta.name: tensor})[0]
        rewritten = rewritten_session.run(None, {input_meta.name: tensor})[0]
        logit_error = float(np.max(np.abs(original - rewritten)))
        original_probability = softmax_leaf(original)
        rewritten_probability = softmax_leaf(rewritten)
        probability_error = float(
            np.max(np.abs(original_probability - rewritten_probability))
        )
        disagreement = int(
            np.count_nonzero(
                (original_probability >= frozen_threshold)
                != (rewritten_probability >= frozen_threshold)
            )
        )
        maximum_logit_error = max(maximum_logit_error, logit_error)
        maximum_probability_error = max(maximum_probability_error, probability_error)
        disagreement_pixels += disagreement
        rows.append(
            {
                "image": str(source_row["image"]),
                "image_sha256": source_row["image_sha256"],
                "maximum_abs_logit_error": logit_error,
                "maximum_abs_leaf_probability_error": probability_error,
                "threshold_disagreement_pixels": disagreement,
            }
        )
    passed = (
        maximum_logit_error <= args.maximum_logit_error
        and maximum_probability_error <= args.maximum_probability_error
        and disagreement_pixels == 0
    )
    report = {
        "schema": "cleaner.vision-openexplorer-se-fold/1.0",
        "claim_scope": "OpenExplorer interface compatibility; not accuracy qualification",
        "source_onnx": str(args.source),
        "source_onnx_sha256": source_hash,
        "source_verification": str(args.verification),
        "source_verification_sha256": verification_hash,
        "output_onnx": str(args.output),
        "output_onnx_sha256": sha256(args.output),
        "rewrite": rewrite_details,
        "verification": {
            "samples": len(rows),
            "frozen_threshold": frozen_threshold,
            "maximum_allowed_abs_logit_error": args.maximum_logit_error,
            "maximum_abs_logit_error": maximum_logit_error,
            "maximum_allowed_abs_probability_error": args.maximum_probability_error,
            "maximum_abs_leaf_probability_error": maximum_probability_error,
            "threshold_disagreement_pixels": disagreement_pixels,
            "rows": rows,
        },
        "passed": passed,
        "limitations": [
            "The rewrite only addresses one numerically dead SE branch.",
            "Equivalence on frozen public images does not prove INT8 or target-vehicle accuracy.",
        ],
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in ("schema", "passed", "output_onnx_sha256")}, indent=2))
    if not passed:
        raise RuntimeError("rewritten ONNX did not pass the frozen equivalence gate")


if __name__ == "__main__":
    main()
