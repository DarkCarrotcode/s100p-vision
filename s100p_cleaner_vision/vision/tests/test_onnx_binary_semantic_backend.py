from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cleaner_vision.backends.onnx_binary_semantic_backend import OnnxBinarySemanticBackend


class _Tensor:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape
        self.type = "tensor(float)"


class _Runtime:
    def get_inputs(self):
        return [_Tensor("images", [1, 3, 8, 12])]

    def get_outputs(self):
        return [_Tensor("leaf_logits", [1, 2, 8, 12])]

    def run(self, names, feeds):
        assert names == ["leaf_logits"]
        assert feeds["images"].shape == (1, 3, 8, 12)
        logits = np.zeros((1, 2, 8, 12), dtype=np.float32)
        logits[:, 1, 2:6, 3:9] = 4.0
        return [logits]


class OnnxBinarySemanticBackendTests(unittest.TestCase):
    def test_hash_bound_runtime_restores_probability_to_original_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "leaf.onnx"
            model.write_bytes(b"test-model")
            image = root / "frame.png"
            cv2.imwrite(str(image), np.zeros((20, 30, 3), dtype=np.uint8))
            backend = OnnxBinarySemanticBackend(
                model,
                expected_sha256=hashlib.sha256(b"test-model").hexdigest(),
                class_names=("background", "fallen_leaf_patch"),
                runtime=_Runtime(),
            )
            probability, timing = backend.predict(image)
            self.assertEqual(probability.shape, (20, 30))
            self.assertGreater(float(probability[10, 15]), 0.9)
            self.assertLess(float(probability[0, 0]), 0.6)
            self.assertGreaterEqual(timing["total"], sum(
                timing[key] for key in ("preprocess", "inference", "postprocess")
            ) - 1e-6)

    def test_wrong_hash_and_contract_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "leaf.onnx"
            model.write_bytes(b"test-model")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                OnnxBinarySemanticBackend(
                    model, expected_sha256="0" * 64,
                    class_names=("background", "leaf"), runtime=_Runtime(),
                )


if __name__ == "__main__":
    unittest.main()
