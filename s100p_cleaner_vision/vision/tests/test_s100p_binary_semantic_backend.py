from __future__ import annotations

import tempfile
import unittest
import hashlib
from pathlib import Path

import numpy as np

from cleaner_vision.backends.s100p_binary_semantic_backend import (
    S100PBinarySemanticBackend,
)


class _Detector:
    input_width = 512
    input_height = 288

    def __init__(self, output: object) -> None:
        self.output = output
        self.calls: list[str] = []

    def predict_probability(self, image: str) -> object:
        self.calls.append(image)
        return self.output


class S100PBinarySemanticBackendTests(unittest.TestCase):
    def test_injected_detector_returns_validated_probability_and_honest_timing(self) -> None:
        detector = _Detector(np.array([[0.0, 0.25], [0.75, 1.0]], dtype=np.float32))
        backend = S100PBinarySemanticBackend(
            "not-installed-test-model.hbm",
            class_names=("road", "traversable_surface"),
            detector=detector,
        )

        probability, timing = backend.predict("frame.jpg")

        np.testing.assert_array_equal(probability, detector.output)
        self.assertEqual(detector.calls, ["frame.jpg"])
        self.assertEqual(backend.model_info.input_width, 512)
        self.assertEqual(backend.model_info.input_height, 288)
        self.assertEqual(backend.model_info.sha256, "0" * 64)
        self.assertEqual(set(timing), {"total"})
        self.assertGreaterEqual(timing["total"], 0.0)

    def test_real_model_file_sha_is_bound_to_model_info(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model = Path(temp_dir) / "surface.hbm"
            model.write_bytes(b"test-hbm")
            backend = S100PBinarySemanticBackend(
                model,
                class_names=("background", "surface"),
                detector=_Detector(np.ones((2, 2), dtype=np.float32)),
            )

            self.assertEqual(
                backend.model_info.sha256,
                hashlib.sha256(b"test-hbm").hexdigest(),
            )
            self.assertEqual(backend.model_info.name, "surface")

    def test_rejects_invalid_configuration_and_detector_contract(self) -> None:
        with self.assertRaises(ValueError):
            S100PBinarySemanticBackend(
                "missing.hbm", class_names=("same", "same"), detector=_Detector([[0.5]])
            )
        with self.assertRaises(ValueError):
            S100PBinarySemanticBackend(
                "missing.hbm", class_names=("a", "b"), confidence=1.0, detector=_Detector([[0.5]])
            )
        with self.assertRaises(TypeError):
            S100PBinarySemanticBackend(
                "missing.hbm", class_names=("a", "b"), detector=object()
            )

    def test_rejects_non_path_input_and_invalid_probability(self) -> None:
        backend = S100PBinarySemanticBackend(
            "missing.hbm", class_names=("a", "b"), detector=_Detector([[0.5]])
        )
        with self.assertRaises(TypeError):
            backend.predict(np.zeros((2, 2, 3), dtype=np.uint8))

        invalid_outputs = (
            np.array([], dtype=np.float32),
            np.zeros((1, 1, 1), dtype=np.float32),
            np.array([[np.nan]], dtype=np.float32),
            np.array([[-0.01]], dtype=np.float32),
            np.array([[1.01]], dtype=np.float32),
        )
        for output in invalid_outputs:
            with self.subTest(output=repr(output)):
                candidate = S100PBinarySemanticBackend(
                    "missing.hbm", class_names=("a", "b"), detector=_Detector(output)
                )
                with self.assertRaises(ValueError):
                    candidate.predict("frame.jpg")

    def test_missing_runtime_model_is_not_silently_accepted(self) -> None:
        with self.assertRaises(FileNotFoundError):
            S100PBinarySemanticBackend(
                "definitely-missing.hbm", class_names=("a", "b")
            )


if __name__ == "__main__":
    unittest.main()
