from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from sanitation_vision.detectors import (
    CompositeDetector,
    LabelMappingDetector,
    OnnxLeafCoverageDetector,
    fractional_crop,
    merged_class_nms,
    translate_detection,
)
from sanitation_vision.taxonomy import normalize_label
from sanitation_vision.types import Detection


class _StubDetector:
    def __init__(self, detections):
        self.detections = detections

    def predict(self, image_path: str):
        return list(self.detections)


class _Meta:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape
        self.type = "tensor(float)"


class _SemanticRuntime:
    def __init__(self, *, nonfinite=False):
        self.inputs = [_Meta("images", [1, 3, 32, 64])]
        self.outputs = [_Meta("leaf_logits", [1, 2, 32, 64])]
        self.nonfinite = nonfinite
        self.last_input = None

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, output_names, feeds):
        self.last_input = feeds["images"]
        logits = np.zeros((1, 2, 32, 64), dtype=np.float32)
        logits[:, 1] = -10.0
        logits[:, 1, 8:24, 16:48] = 10.0
        if self.nonfinite:
            logits[0, 1, 0, 0] = np.nan
        return [logits]


class DetectorTests(unittest.TestCase):
    def test_fractional_crop_and_detection_translation_preserve_full_frame_coordinates(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        cropped, offset_x, offset_y = fractional_crop(
            image, (0.0, 0.25, 1.0, 1.0)
        )
        self.assertEqual(cropped.shape, (75, 200, 3))
        self.assertEqual((offset_x, offset_y), (0, 25))

        translated = translate_detection(
            Detection(
                "road_hazard",
                0.8,
                (10.0, 5.0, 30.0, 25.0),
                polygon=((10.0, 5.0), (30.0, 5.0), (30.0, 25.0)),
                track_id=7,
                dynamic=True,
            ),
            offset_x,
            offset_y,
        )
        self.assertEqual(translated.bbox_xyxy, (10.0, 30.0, 30.0, 50.0))
        self.assertEqual(
            translated.polygon,
            ((10.0, 30.0), (30.0, 30.0), (30.0, 50.0)),
        )
        self.assertEqual(translated.track_id, 7)
        self.assertTrue(translated.dynamic)

    def test_fractional_crop_rejects_invalid_or_empty_boxes(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "in-bounds"):
            fractional_crop(image, (0.0, 0.5, 1.1, 1.0))
        with self.assertRaisesRegex(ValueError, "two- or three-dimensional"):
            fractional_crop(
                np.zeros((1, 2, 3, 4), dtype=np.uint8),
                (0.0, 0.0, 1.0, 1.0),
            )
        with self.assertRaisesRegex(ValueError, "empty"):
            fractional_crop(np.zeros((1, 1), dtype=np.uint8), (0.0, 0.0, 0.1, 0.1))

    def test_coco_animal_species_normalizes_for_dynamic_mapping(self):
        self.assertEqual(normalize_label("dog"), "animal")
        self.assertEqual(normalize_label("giraffe"), "animal")

    def test_composite_merges_duplicate_class_only(self):
        litter_a = Detection("litter", 0.90, (10, 10, 30, 30))
        litter_b = Detection("litter", 0.70, (11, 11, 30, 30))
        person = Detection("person", 0.80, (10, 10, 30, 30))
        detector = CompositeDetector([_StubDetector([litter_a]), _StubDetector([litter_b, person])])
        output = detector.predict("unused.jpg")
        self.assertEqual([item.label for item in output], ["litter", "person"])
        self.assertEqual(output[0].score, 0.90)

    def test_merged_nms_keeps_separate_objects(self):
        detections = [
            Detection("leaf", 0.8, (0, 0, 10, 10)),
            Detection("leaf", 0.7, (20, 20, 30, 30)),
        ]
        self.assertEqual(len(merged_class_nms(detections)), 2)

    def test_strict_label_mapping_separates_candidate_litter_and_bin(self):
        source = _StubDetector([
            Detection("Plastic", 0.9, (0, 0, 10, 10)),
            Detection("Trash bin", 0.8, (20, 0, 30, 20)),
        ])
        mapped = LabelMappingDetector(source, {
            "Plastic": "candidate_plastic",
            "Trash bin": "bin",
        }).predict("unused.jpg")
        self.assertEqual([item.label for item in mapped], ["candidate_plastic", "bin"])

    def test_strict_label_mapping_rejects_unreviewed_source_class(self):
        source = _StubDetector([Detection("unknown source class", 0.9, (0, 0, 10, 10))])
        detector = LabelMappingDetector(source, {"Plastic": "candidate_plastic"})
        with self.assertRaisesRegex(ValueError, "unmapped detector label"):
            detector.predict("unused.jpg")

    def test_semantic_leaf_onnx_adapter_returns_polygon_contract(self):
        runtime = _SemanticRuntime()
        detector = OnnxLeafCoverageDetector(
            "injected.onnx", confidence=0.3, minimum_component_area_px=64,
            runtime=runtime,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            Image.new("RGB", (128, 64), color=(120, 130, 140)).save(path)
            result = detector.predict(str(path))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "leaf")
        self.assertGreater(len(result[0].polygon), 3)
        # Bilinear resizing softens the component boundary, while the interior
        # remains effectively certain.
        self.assertGreater(result[0].score, 0.95)
        self.assertEqual(runtime.last_input.shape, (1, 3, 32, 64))
        self.assertEqual(
            detector.runtime_contract()["schema"],
            "sanitation-onnx-semantic-runtime-contract/1",
        )

    def test_semantic_leaf_onnx_adapter_rejects_nonfinite_output(self):
        detector = OnnxLeafCoverageDetector(
            "injected.onnx", runtime=_SemanticRuntime(nonfinite=True)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            Image.new("RGB", (128, 64)).save(path)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                detector.predict(str(path))


if __name__ == "__main__":
    unittest.main()
