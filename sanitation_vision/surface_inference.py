from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Protocol

import numpy as np
from PIL import Image


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _softmax_channel_one(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=0, keepdims=True)
    exponent = np.exp(shifted)
    return exponent[1] / exponent.sum(axis=0)


def _resize_float(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a 2-D float map without making OpenCV mandatory."""
    try:
        import cv2
    except ImportError:
        return np.asarray(
            Image.fromarray(array.astype(np.float32), mode="F").resize(
                size, Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    return cv2.resize(
        array.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
    ).astype(np.float32, copy=False)


@dataclass(frozen=True)
class SurfacePrediction:
    mask: np.ndarray
    probability: np.ndarray
    provenance: dict


class TraversableSurfaceModel(Protocol):
    model_sha256: str
    runtime_backend: str

    def runtime_contract(self) -> dict: ...

    def predict(self, image_path: str) -> SurfacePrediction: ...


class OnnxTraversableSurfaceModel:
    """Hash-bound public-development ONNX traversable-surface adapter.

    This adapter deliberately cannot claim target-vehicle qualification. Target
    motion still requires an independently validated S100P HBM model and the
    target-vehicle evidence contract enforced by ``SequenceProcessor``.
    """

    def __init__(
        self,
        model_path: str,
        verification_path: str,
        *,
        runtime=None,
    ):
        model = Path(model_path).resolve()
        verification = Path(verification_path).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        if not verification.is_file():
            raise FileNotFoundError(verification)
        payload = json.loads(verification.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("surface verification report must be an object")
        if payload.get("schema") != "goose-traversable-surface-lraspp-onnx-verification/1":
            raise ValueError("unsupported traversable-surface verification schema")
        if payload.get("semantic_role") != "traversable_surface":
            raise ValueError("verification report is not for traversable surface")
        if payload.get("evidence_scope") != "public_model_export":
            raise ValueError("surface ONNX adapter accepts only public development evidence")
        if payload.get("passed") is not True:
            raise ValueError("surface ONNX numerical verification did not pass")
        model_sha256 = _sha256(model)
        if payload.get("onnx_sha256") != model_sha256:
            raise ValueError("surface ONNX SHA-256 differs from verification report")
        if payload.get("onnx_bytes") != model.stat().st_size:
            raise ValueError("surface ONNX byte size differs from verification report")
        threshold = payload.get("frozen_threshold")
        if not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) < 1.0:
            raise ValueError("surface verification report has an invalid frozen threshold")

        expected_input = payload.get("input")
        expected_output = payload.get("output")
        if not isinstance(expected_input, dict) or not isinstance(expected_output, dict):
            raise ValueError("surface verification report lacks tensor contracts")
        if runtime is None:
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError(
                    "ONNX Runtime is required for traversable-surface inference"
                ) from error
            runtime = ort.InferenceSession(
                str(model), providers=["CPUExecutionProvider"]
            )
        inputs = list(runtime.get_inputs())
        outputs = list(runtime.get_outputs())
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("surface model must expose exactly one input and one output")
        input_shape = tuple(inputs[0].shape)
        output_shape = tuple(outputs[0].shape)
        if input_shape != tuple(expected_input.get("shape", ())):
            raise ValueError("surface runtime input shape differs from verified contract")
        if output_shape != tuple(expected_output.get("shape", ())):
            raise ValueError("surface runtime output shape differs from verified contract")
        if input_shape[:2] != (1, 3) or len(input_shape) != 4:
            raise ValueError(f"invalid surface input shape: {input_shape}")
        if output_shape != (1, 2, input_shape[2], input_shape[3]):
            raise ValueError(f"invalid surface output shape: {output_shape}")
        if str(inputs[0].name) != expected_input.get("name"):
            raise ValueError("surface runtime input name differs from verified contract")
        if str(outputs[0].name) != expected_output.get("name"):
            raise ValueError("surface runtime output name differs from verified contract")
        if str(getattr(inputs[0], "type", "")) != expected_input.get("type"):
            raise ValueError("surface runtime input dtype differs from verified contract")
        if str(getattr(outputs[0], "type", "")) != expected_output.get("type"):
            raise ValueError("surface runtime output dtype differs from verified contract")

        self.model_path = model
        self.verification_path = verification
        self.model_sha256 = model_sha256
        self.verification_sha256 = _sha256(verification)
        self.runtime_backend = "onnxruntime-cpu"
        self.model_protocol = "semantic-logits"
        self.runtime = runtime
        self.input_name = str(inputs[0].name)
        self.output_name = str(outputs[0].name)
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.threshold = float(threshold)

    def runtime_contract(self) -> dict:
        return {
            "schema": "sanitation-onnx-semantic-runtime-contract/1",
            "task": "traversable_surface_semantic_segmentation",
            "evidence_scope": "public_development_only",
            "qualified_for_target_vehicle": False,
            "model": str(self.model_path),
            "model_sha256": self.model_sha256,
            "verification": str(self.verification_path),
            "verification_sha256": self.verification_sha256,
            "input": {
                "name": self.input_name,
                "shape": [1, 3, self.input_height, self.input_width],
                "dtype": "tensor(float)",
                "semantics": "RGB float32 NCHW in [0,1]; normalization embedded",
            },
            "output": {
                "name": self.output_name,
                "shape": [1, 2, self.input_height, self.input_width],
                "dtype": "tensor(float)",
                "semantics": "nontraversable/traversable logits",
            },
            "frozen_threshold": self.threshold,
        }

    def predict(self, image_path: str) -> SurfacePrediction:
        source = Path(image_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        started = time.perf_counter()
        try:
            with Image.open(source) as handle:
                original = handle.convert("RGB")
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read surface inference image: {source}") from error
        original_size = original.size
        resized = original.resize(
            (self.input_width, self.input_height), Image.Resampling.BILINEAR
        )
        tensor = (
            np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        )
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        inference_started = time.perf_counter()
        logits = np.asarray(
            self.runtime.run([self.output_name], {self.input_name: tensor})[0]
        )
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        expected = (1, 2, self.input_height, self.input_width)
        if logits.shape != expected or not np.issubdtype(logits.dtype, np.floating):
            raise ValueError(
                f"surface runtime returned {logits.dtype} {logits.shape}, expected floating {expected}"
            )
        if not np.all(np.isfinite(logits)):
            raise ValueError("surface runtime returned non-finite logits")
        # Match validation: resize logits to source resolution first, then softmax.
        original_logits = np.stack(
            [_resize_float(logits[0, channel], original_size) for channel in range(2)]
        )
        probability = _softmax_channel_one(original_logits).astype(np.float32)
        if probability.shape != (original_size[1], original_size[0]):
            raise ValueError("surface probability shape differs from source image")
        if not np.all(np.isfinite(probability)):
            raise ValueError("surface postprocessing produced non-finite probabilities")
        mask = probability >= self.threshold
        positive_pixels = int(np.count_nonzero(mask))
        return SurfacePrediction(
            mask=mask,
            probability=probability,
            provenance={
                "kind": "onnx_public_development_model",
                "valid": True,
                "required": False,
                "qualified_for_target_vehicle": False,
                "error": None,
                "image": str(source),
                "image_sha256": _sha256(source),
                "model": str(self.model_path),
                "model_sha256": self.model_sha256,
                "verification": str(self.verification_path),
                "verification_sha256": self.verification_sha256,
                "threshold": self.threshold,
                "input_size": [self.input_width, self.input_height],
                "output_size": list(original_size),
                "positive_pixels": positive_pixels,
                "positive_fraction": positive_pixels / mask.size,
                "inference_ms": inference_ms,
                "end_to_end_ms": (time.perf_counter() - started) * 1000.0,
            },
        )


class S100PHbmTraversableSurfaceModel:
    """S100/S100P two-plane NV12 adapter for one surface-logits HBM graph.

    Qualification is intentionally external: the adapter proves runtime tensor
    behavior, while ``SequenceProcessor`` binds it to target validation
    evidence before a generated mask may participate in motion authorization.
    """

    runtime_backend = "s100p-hbm"
    model_protocol = "semantic-logits"

    def __init__(
        self,
        model_path: str,
        *,
        threshold: float,
        runtime=None,
    ):
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError("surface HBM threshold must be between zero and one")
        model = Path(model_path).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
        if runtime is None:
            try:
                from hbm_runtime import HB_HBMRuntime
            except ImportError as error:
                raise RuntimeError(
                    "S100P surface inference requires the board hbm-runtime package"
                ) from error
            runtime = HB_HBMRuntime(str(model))
        model_names = list(getattr(runtime, "model_names", []))
        if len(model_names) != 1:
            raise ValueError("surface HBM must expose exactly one model")
        model_name = str(model_names[0])
        input_names = list(getattr(runtime, "input_names", {}).get(model_name, []))
        input_shapes = getattr(runtime, "input_shapes", {}).get(model_name, {})
        if len(input_names) != 2 or not isinstance(input_shapes, dict):
            raise ValueError("surface HBM must expose exactly two input planes")
        shapes = {
            str(name): tuple(int(value) for value in input_shapes[name])
            for name in input_names
        }
        y_candidates = [
            (name, shape) for name, shape in shapes.items()
            if len(shape) == 4 and shape[0] == 1 and shape[3] == 1
            and shape[1] > 0 and shape[2] > 0
            and shape[1] % 2 == 0 and shape[2] % 2 == 0
        ]
        pairs = []
        for y_name, y_shape in y_candidates:
            expected_uv = (1, y_shape[1] // 2, y_shape[2] // 2, 2)
            for uv_name, uv_shape in shapes.items():
                if uv_name != y_name and uv_shape == expected_uv:
                    pairs.append((y_name, uv_name, y_shape))
        if len(pairs) != 1:
            raise ValueError("surface HBM Y/UV planes cannot be uniquely matched by shape")
        y_name, uv_name, y_shape = pairs[0]
        output_names = list(getattr(runtime, "output_names", {}).get(model_name, []))
        output_shapes = getattr(runtime, "output_shapes", {}).get(model_name, {})
        if len(output_names) != 1 or not isinstance(output_shapes, dict):
            raise ValueError("surface HBM must expose exactly one output")
        output_name = str(output_names[0])
        if set(output_shapes) != {output_name}:
            raise ValueError("surface HBM output_shapes do not match declared outputs")
        output_shape = tuple(int(value) for value in output_shapes[output_name])
        input_height, input_width = y_shape[1], y_shape[2]
        nchw = (1, 2, input_height, input_width)
        nhwc = (1, input_height, input_width, 2)
        if output_shape == nchw:
            output_layout = "NCHW"
        elif output_shape == nhwc:
            output_layout = "NHWC"
        else:
            raise ValueError(
                f"surface HBM output is {output_shape}, expected {nchw} or {nhwc}"
            )
        input_dtypes = getattr(runtime, "input_dtypes", {}).get(model_name, {})
        output_dtypes = getattr(runtime, "output_dtypes", {}).get(model_name, {})

        self.model_path = model
        self.model_sha256 = _sha256(model)
        self.runtime = runtime
        self.model_name = model_name
        self.input_names = input_names
        self.input_shapes = shapes
        self.y_name = y_name
        self.uv_name = uv_name
        self.input_height = input_height
        self.input_width = input_width
        self.input_dtypes = {
            name: str(input_dtypes.get(name, "unknown")) for name in input_names
        }
        self.output_name = output_name
        self.output_shape = output_shape
        self.output_layout = output_layout
        self.output_dtype = str(output_dtypes.get(output_name, "unknown"))
        self.threshold = float(threshold)

    def runtime_contract(self) -> dict:
        return {
            "schema": "sanitation-s100p-hbm-runtime-contract/1",
            "model_name": self.model_name,
            "task": "traversable_surface_semantic_segmentation",
            "class_names": ["nontraversable", "traversable"],
            "input_size_wh": [self.input_width, self.input_height],
            "input_resize": "direct_bilinear_nv12",
            "inputs": [
                {
                    "name": name,
                    "shape": list(self.input_shapes[name]),
                    "dtype": self.input_dtypes[name],
                    "plane": "Y" if name == self.y_name else "UV",
                }
                for name in self.input_names
            ],
            "outputs_declared": [{
                "name": self.output_name,
                "shape": list(self.output_shape),
                "dtype": self.output_dtype,
                "layout": self.output_layout,
            }],
            "decode_output_order": [self.output_name],
            "postprocess": "resize logits to source, softmax channel 1, threshold",
        }

    def _preprocess(self, image_path: Path) -> tuple[dict[str, np.ndarray], int, int]:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for S100P NV12 preprocessing") from error
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read image for surface HBM inference: {image_path}")
        image_height, image_width = image.shape[:2]
        resized = cv2.resize(
            image, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        area = self.input_height * self.input_width
        planar = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV_I420).reshape(area * 3 // 2)
        y = planar[:area].reshape(1, self.input_height, self.input_width, 1)
        u = planar[area : area + area // 4].reshape(
            self.input_height // 2, self.input_width // 2
        )
        v = planar[area + area // 4 :].reshape(
            self.input_height // 2, self.input_width // 2
        )
        uv = np.stack((u, v), axis=-1)[None]
        return {
            self.y_name: np.ascontiguousarray(y),
            self.uv_name: np.ascontiguousarray(uv),
        }, image_width, image_height

    def predict(self, image_path: str) -> SurfacePrediction:
        source = Path(image_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        started = time.perf_counter()
        feed, image_width, image_height = self._preprocess(source)
        inference_started = time.perf_counter()
        raw = self.runtime.run(feed)
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        if self.model_name not in raw or not isinstance(raw[self.model_name], dict):
            raise ValueError("surface HBM returned an unexpected model-output mapping")
        outputs = raw[self.model_name]
        if set(outputs) != {self.output_name}:
            raise ValueError("surface HBM output set changed after model load")
        logits = np.asarray(outputs[self.output_name])
        if tuple(logits.shape) != self.output_shape:
            raise ValueError("surface HBM output shape changed after model load")
        if not np.issubdtype(logits.dtype, np.floating):
            raise ValueError("surface HBM returned integer logits without dequantization")
        if not np.all(np.isfinite(logits)):
            raise ValueError("surface HBM returned non-finite logits")
        if self.output_layout == "NHWC":
            logits = logits.transpose(0, 3, 1, 2)
        original_logits = np.stack([
            _resize_float(logits[0, channel], (image_width, image_height))
            for channel in range(2)
        ])
        probability = _softmax_channel_one(original_logits).astype(np.float32)
        mask = probability >= self.threshold
        positive_pixels = int(np.count_nonzero(mask))
        return SurfacePrediction(
            mask=mask,
            probability=probability,
            provenance={
                "kind": "s100p_hbm_surface_model",
                "valid": True,
                "required": False,
                "qualified_for_target_vehicle": False,
                "error": None,
                "image": str(source),
                "image_sha256": _sha256(source),
                "model": str(self.model_path),
                "model_sha256": self.model_sha256,
                "runtime_backend": self.runtime_backend,
                "runtime_contract": self.runtime_contract(),
                "threshold": self.threshold,
                "input_size": [self.input_width, self.input_height],
                "output_size": [image_width, image_height],
                "positive_pixels": positive_pixels,
                "positive_fraction": positive_pixels / mask.size,
                "inference_ms": inference_ms,
                "end_to_end_ms": (time.perf_counter() - started) * 1000.0,
            },
        )
