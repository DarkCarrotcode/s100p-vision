from dataclasses import dataclass
import unittest

from cleaner_vision.flat_ground_obstacles import (
    FUSED_OBSTACLE_CLASS_TABLE,
    FlatGroundObstacleFusionBackend,
)
from cleaner_vision.tracker import CandidateDetection


@dataclass(frozen=True)
class _Model:
    name: str
    input_width: int = 640
    input_height: int = 640
    sha256: str = "a" * 64


class _Backend:
    def __init__(self, name, detections, sha="a" * 64):
        self.model_info = _Model(name=name, sha256=sha)
        self.detections = detections

    def predict(self, _image):
        return self.detections, {
            "preprocess": 1.0, "inference": 2.0, "postprocess": 3.0, "total": 6.0
        }


class FlatGroundObstacleFusionBackendTests(unittest.TestCase):
    def test_fuses_classes_and_removes_overlapping_generic_dynamic_box(self) -> None:
        primary = _Backend("roadwork", [
            CandidateDetection(0, "static_obstacle", 0.8, (0, 0, 10, 10)),
            CandidateDetection(1, "dynamic_obstacle", 0.6, (20, 20, 40, 60)),
            CandidateDetection(1, "dynamic_obstacle", 0.5, (80, 20, 100, 60)),
        ])
        auxiliary = _Backend("coco", [
            CandidateDetection(0, "person", 0.9, (20, 20, 40, 60)),
            CandidateDetection(1, "vehicle", 0.7, (120, 20, 180, 80)),
        ], sha="b" * 64)
        backend = FlatGroundObstacleFusionBackend(primary, auxiliary)
        detections, timing = backend.predict("frame.jpg")
        self.assertEqual(
            [(row.class_id, row.class_name) for row in detections],
            [(2, "person"), (0, "static_obstacle"), (3, "vehicle"), (1, "dynamic_obstacle")],
        )
        self.assertEqual(timing["preprocess"], 2.0)
        self.assertEqual(timing["inference"], 4.0)
        self.assertEqual(timing["postprocess"], 6.0)
        self.assertGreaterEqual(timing["total"], 12.0)
        self.assertEqual(backend.class_table, FUSED_OBSTACLE_CLASS_TABLE)
        self.assertNotEqual(backend.model_info.sha256, primary.model_info.sha256)

    def test_rejects_unexpected_classes(self) -> None:
        primary = _Backend("roadwork", [
            CandidateDetection(0, "cone", 0.8, (0, 0, 10, 10))
        ])
        auxiliary = _Backend("coco", [], sha="b" * 64)
        backend = FlatGroundObstacleFusionBackend(primary, auxiliary)
        with self.assertRaisesRegex(ValueError, "unexpected fused obstacle classes"):
            backend.predict("frame.jpg")


if __name__ == "__main__":
    unittest.main()
