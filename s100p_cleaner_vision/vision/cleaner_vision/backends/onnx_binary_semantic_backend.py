from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any

from ..protocol import ModelInfo


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OnnxBinarySemanticBackend:
    """Hash-bound host backend for a fixed-shape two-logit semantic ONNX.

    This exists for reproducible real-image development evidence. It is not a
    substitute for OpenExplorer INT8 conversion or S100P HBM measurement.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        expected_sha256: str,
        class_names: tuple[str, str],
        runtime: Any | None = None,
    ) -> None:
        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = str(expected_sha256).lower()
        if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
            raise ValueError("expected_sha256 must be 64 lowercase hexadecimal characters")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"ONNX SHA-256 mismatch: {actual}")
        names = tuple(str(value).strip() for value in class_names)
        if len(names) != 2 or any(not value for value in names) or len(set(names)) != 2:
            raise ValueError("binary semantic ONNX requires two unique class names")
        if runtime is None:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("ONNX Runtime is required for host semantic inference") from error
            runtime = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = list(runtime.get_inputs())
        outputs = list(runtime.get_outputs())
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("binary semantic ONNX must expose one input and one output")
        input_shape = tuple(inputs[0].shape)
        output_shape = tuple(outputs[0].shape)
        if (
            len(input_shape) != 4
            or input_shape[0] != 1
            or input_shape[1] != 3
            or any(not isinstance(value, int) or value <= 0 for value in input_shape)
        ):
            raise ValueError(f"invalid semantic ONNX input shape: {input_shape}")
        expected_output = (1, 2, input_shape[2], input_shape[3])
        if output_shape != expected_output:
            raise ValueError(
                f"invalid semantic ONNX output shape: {output_shape}; expected {expected_output}"
            )
        if str(getattr(inputs[0], "type", "")) != "tensor(float)" or str(
            getattr(outputs[0], "type", "")
        ) != "tensor(float)":
            raise ValueError("semantic ONNX input/output dtype must be tensor(float)")
        self.runtime = runtime
        self.input_name = str(inputs[0].name)
        self.output_name = str(outputs[0].name)
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.class_names = names
        self.model_info = ModelInfo(
            path.stem,
            "onnx-host-development",
            self.input_width,
            self.input_height,
            "onnxruntime-cpu-binary-semantic",
            actual,
        )

    def predict(self, image: str | Path) -> tuple[Any, dict[str, float]]:
        if not isinstance(image, (str, Path)):
            raise TypeError("ONNX binary semantic backend requires an image path")
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("OpenCV and NumPy are required for host semantic inference") from error
        started = time.perf_counter_ns()
        bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode semantic input image: {image}")
        original_height, original_width = bgr.shape[:2]
        resized = cv2.resize(
            bgr, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        preprocessed = time.perf_counter_ns()
        logits = np.asarray(
            self.runtime.run([self.output_name], {self.input_name: tensor})[0]
        )
        inferred = time.perf_counter_ns()
        expected = (1, 2, self.input_height, self.input_width)
        if logits.shape != expected or not np.issubdtype(logits.dtype, np.floating):
            raise ValueError(f"semantic ONNX returned {logits.dtype} {logits.shape}, expected floating {expected}")
        if not np.all(np.isfinite(logits)):
            raise ValueError("semantic ONNX returned non-finite logits")
        values = logits.astype(np.float32)
        shifted = values - values.max(axis=1, keepdims=True)
        exponent = np.exp(np.clip(shifted, -80.0, 0.0))
        probability = exponent[:, 1] / exponent.sum(axis=1)
        restored = cv2.resize(
            probability[0], (original_width, original_height), interpolation=cv2.INTER_LINEAR
        )
        completed = time.perf_counter_ns()
        timing = {
            "preprocess": (preprocessed - started) / 1_000_000.0,
            "inference": (inferred - preprocessed) / 1_000_000.0,
            "postprocess": (completed - inferred) / 1_000_000.0,
            "total": (completed - started) / 1_000_000.0,
        }
        if not all(math.isfinite(value) and value >= 0.0 for value in timing.values()):
            raise RuntimeError("semantic ONNX timing is invalid")
        return restored.astype(np.float32, copy=False), timing
