from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from cleaner_vision.hbm_dataset_evaluation import (
    average_precision,
    directory_manifest,
    evaluate_dataset,
    read_yolo_truth,
)
from cleaner_vision.protocol import ModelInfo


@dataclass(frozen=True)
class _Detection:
    class_id: int
    class_name: str
    score: float
    bbox_xyxy_px: tuple[float, float, float, float]


class _Runtime:
    confidence = 0.001
    iou = 0.55

    @staticmethod
    def runtime_contract():
        return {"schema": "sanitation-s100p-hbm-runtime-contract/1"}


class _Backend:
    model_info = ModelInfo("candidate", "test", 640, 640, "test-hbm", "b" * 64)
    _detector = _Runtime()

    def predict(self, _image):
        return [
            _Detection(0, "litter", 0.9, (25.0, 25.0, 75.0, 75.0)),
            _Detection(0, "litter", 0.2, (0.0, 0.0, 10.0, 10.0)),
        ], {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0, "total": 6.0}


class HbmDatasetEvaluationTests(unittest.TestCase):
    def test_yolo_truth_and_perfect_ap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            label = Path(directory) / "frame.txt"
            label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            boxes = read_yolo_truth(label, image_width=100, image_height=100)
        self.assertEqual(boxes, [(25.0, 25.0, 75.0, 75.0)])
        ap = average_precision(
            {"frame.jpg": boxes},
            [{"image_id": "frame.jpg", "score": 0.9, "bbox_xyxy": list(boxes[0])}],
            iou_threshold=0.5,
        )
        self.assertEqual(ap, 1.0)

    def test_evaluation_binds_manifests_and_keeps_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images" / "test"
            label_dir = root / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            image = image_dir / "frame.jpg"
            Image.new("RGB", (100, 100), "black").save(image)
            label = label_dir / "frame.txt"
            label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            image_hash = directory_manifest(image_dir, [image])["manifest_sha256"]
            label_hash = directory_manifest(label_dir, [label])["manifest_sha256"]
            report, records = evaluate_dataset(
                _Backend(), root, split="test", fixed_threshold=0.11,
                ap_iou_thresholds=(0.50,),
                expected_image_manifest=image_hash,
                expected_label_manifest=label_hash,
                progress_every=0,
            )
        self.assertEqual(report["fixed_iou50"]["tp"], 1)
        self.assertEqual(report["fixed_iou50"]["fp"], 1)
        self.assertEqual(report["fixed_iou50"]["fn"], 0)
        self.assertEqual(report["dataset"]["ground_truth_count"], 1)
        self.assertEqual(len(records), 1)
        self.assertFalse(report["motion_authorized"])

    def test_manifest_mismatch_and_unknown_class_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images" / "test"
            label_dir = root / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (10, 10), "black").save(image_dir / "frame.jpg")
            (label_dir / "frame.txt").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest"):
                evaluate_dataset(
                    _Backend(), root, split="test", fixed_threshold=0.11,
                    ap_iou_thresholds=(0.50,), expected_image_manifest="0" * 64,
                    progress_every=0,
                )


if __name__ == "__main__":
    unittest.main()
