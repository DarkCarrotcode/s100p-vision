from dataclasses import dataclass
import unittest

from cleaner_vision.coco_obstacles import (
    COCO80_INTERNAL_NAMES,
    COCO_DYNAMIC_INTERNAL_NAMES,
    COCODynamicObstacleBackend,
    OBSTACLE_CLASS_TABLE,
    dynamic_source_classes,
)
from cleaner_vision.tracker import CandidateDetection


@dataclass(frozen=True)
class _Model:
    name: str = "coco"


class _Backend:
    class_names = COCO80_INTERNAL_NAMES
    model_info = _Model()
    _detector = object()

    def predict(self, _image):
        return [
            CandidateDetection(0, "coco_person", 0.9, (1, 2, 30, 40)),
            CandidateDetection(2, "coco_car", 0.8, (40, 2, 90, 50)),
            CandidateDetection(16, "coco_dog", 0.7, (3, 50, 20, 80)),
            CandidateDetection(39, "coco_bottle", 0.6, (100, 60, 110, 90)),
        ], {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0, "total": 6.0}


class COCODynamicObstacleBackendTests(unittest.TestCase):
    def test_collapses_only_motion_relevant_classes(self) -> None:
        backend = COCODynamicObstacleBackend(_Backend())
        detections, timing = backend.predict("frame.jpg")
        self.assertEqual([(row.class_id, row.class_name) for row in detections], [
            (0, "person"), (1, "vehicle"), (2, "animal")
        ])
        self.assertEqual(timing["inference"], 2.0)
        self.assertIs(backend.model_info, _Backend.model_info)
        self.assertEqual(backend.class_table, OBSTACLE_CLASS_TABLE)

    def test_requires_exact_coco_channel_order(self) -> None:
        backend = _Backend()
        backend.class_names = COCO80_INTERNAL_NAMES[::-1]
        with self.assertRaisesRegex(ValueError, "canonical 80-channel"):
            COCODynamicObstacleBackend(backend)

    def test_audit_mapping_is_disjoint(self) -> None:
        mapping = dynamic_source_classes()
        flattened = [name for values in mapping.values() for name in values]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertIn("coco_person", mapping["person"])
        self.assertIn("coco_truck", mapping["vehicle"])
        self.assertIn("coco_dog", mapping["animal"])
        self.assertEqual(set(flattened), set(COCO_DYNAMIC_INTERNAL_NAMES))


if __name__ == "__main__":
    unittest.main()
