from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from cleaner_vision.hbm_multiclass_threshold_selection import (
    evaluate_validation,
    match_counts,
    read_yolo_truth,
    select_threshold,
    threshold_values,
)
from cleaner_vision.protocol import ModelInfo


CLASSES = ("candidate_plastic", "candidate_pile", "candidate_face_mask", "bin")


@dataclass(frozen=True)
class _Detection:
    class_id: int
    class_name: str
    score: float
    bbox_xyxy_px: tuple[float, float, float, float]


class _Runtime:
    confidence = 0.01
    iou = 0.55

    @staticmethod
    def runtime_contract():
        return {"schema": "sanitation-s100p-hbm-runtime-contract/1"}


class _Backend:
    model_info = ModelInfo("candidate", "test", 640, 640, "test-hbm", "c" * 64)
    class_names = CLASSES
    _detector = _Runtime()

    def predict(self, _image):
        return [
            _Detection(0, CLASSES[0], 0.8, (25.0, 25.0, 75.0, 75.0)),
            _Detection(3, CLASSES[3], 0.2, (0.0, 0.0, 10.0, 10.0)),
        ], {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0, "total": 6.0}


class HbmMulticlassThresholdSelectionTests(unittest.TestCase):
    def test_read_truth_preserves_class_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.txt"
            path.write_text("0 0.5 0.5 0.5 0.5\n3 0.2 0.2 0.1 0.1\n", encoding="utf-8")
            rows = read_yolo_truth(path, image_width=100, image_height=100, class_names=CLASSES)
        self.assertEqual([row["label"] for row in rows], [CLASSES[0], CLASSES[3]])
        self.assertEqual(rows[0]["bbox_xyxy"], [25.0, 25.0, 75.0, 75.0])

    def test_threshold_selection_is_deterministic(self) -> None:
        curve = [
            {"threshold": 0.1, "recall": 0.8, "precision": 0.4, "f1": 0.533},
            {"threshold": 0.2, "recall": 0.5, "precision": 0.8, "f1": 0.615},
            {"threshold": 0.3, "recall": 0.4, "precision": 1.0, "f1": 0.571},
        ]
        selected, met, _reason = select_threshold(curve, minimum_recall=0.5)
        self.assertTrue(met)
        self.assertEqual(selected["threshold"], 0.2)
        self.assertEqual(threshold_values(0.01, 0.03, 0.01), [0.01, 0.02, 0.03])

    def test_matching_is_same_class_and_score_ordered(self) -> None:
        truth = [{"image_id": "a.jpg", "label": CLASSES[0], "bbox_xyxy": [0, 0, 10, 10]}]
        predictions = [
            {"image_id": "a.jpg", "label": CLASSES[3], "score": 0.9, "bbox_xyxy": [0, 0, 10, 10]},
            {"image_id": "a.jpg", "label": CLASSES[0], "score": 0.8, "bbox_xyxy": [0, 0, 10, 10]},
        ]
        result = match_counts(truth, predictions, label=CLASSES[0], score_threshold=0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))

    def test_validation_report_binds_data_and_never_opens_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images" / "val"
            label_dir = root / "labels" / "val"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (100, 100), "black").save(image_dir / "frame.jpg")
            (label_dir / "frame.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            dataset_yaml = root / "dataset.yaml"
            dataset_report = root / "report.json"
            dataset_yaml.write_text("names: {}\n", encoding="utf-8")
            dataset_report.write_text("{}\n", encoding="utf-8")
            report, records = evaluate_validation(
                _Backend(), root, class_names=CLASSES,
                inference_floor=0.01, maximum_threshold=0.81, threshold_step=0.1,
                minimum_recall=0.5, dataset_yaml=dataset_yaml,
                dataset_report=dataset_report, progress_every=0,
            )
        self.assertEqual(report["selection_split"], "val")
        self.assertFalse(report["public_test_opened_by_this_run"])
        self.assertEqual(report["classes"][CLASSES[0]]["threshold"], 0.71)
        self.assertEqual(report["micro_at_selected_class_thresholds"]["tp"], 1)
        self.assertEqual(len(records), 1)
        self.assertFalse(report["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
