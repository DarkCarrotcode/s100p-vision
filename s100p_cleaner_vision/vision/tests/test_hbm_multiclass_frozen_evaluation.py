from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from cleaner_vision.hbm_multiclass_frozen_evaluation import (
    evaluate_frozen_test,
    load_frozen_thresholds,
)
from cleaner_vision.hbm_multiclass_threshold_selection import DEFAULT_CLASSES
from cleaner_vision.protocol import ModelInfo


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
    model_info = ModelInfo("candidate", "test", 640, 640, "test-hbm", "d" * 64)
    class_names = DEFAULT_CLASSES
    _detector = _Runtime()

    def predict(self, _image):
        return [
            _Detection(0, DEFAULT_CLASSES[0], 0.8, (25.0, 25.0, 75.0, 75.0)),
            _Detection(3, DEFAULT_CLASSES[3], 0.8, (0.0, 0.0, 10.0, 10.0)),
        ], {"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0, "total": 6.0}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HbmMulticlassFrozenEvaluationTests(unittest.TestCase):
    def test_threshold_loader_rejects_tampering_and_opened_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.hbm"
            yaml = root / "dataset.yaml"
            dataset_report = root / "report.json"
            threshold_report = root / "thresholds.json"
            model.write_bytes(b"model")
            yaml.write_text("names: {}\n", encoding="utf-8")
            dataset_report.write_text("{}\n", encoding="utf-8")
            report = {
                "schema": "cleaner.vision-s100p-hbm-multiclass-validation-thresholds/1.0",
                "selection_split": "val",
                "model": {"sha256": sha(model)},
                "classes_order": list(DEFAULT_CLASSES),
                "all_recall_constraints_met": True,
                "public_test_opened_by_this_run": False,
                "dataset": {
                    "yaml": {"sha256": sha(yaml)},
                    "report": {"sha256": sha(dataset_report)},
                },
                "inference_floor": 0.01,
                "classes": {
                    name: {"threshold": 0.2, "recall_constraint_met": True}
                    for name in DEFAULT_CLASSES
                },
            }
            threshold_report.write_text(json.dumps(report), encoding="utf-8")
            thresholds, _ = load_frozen_thresholds(
                threshold_report, expected_sha256=sha(threshold_report),
                model_sha256=sha(model), dataset_yaml=yaml,
                dataset_report=dataset_report, class_names=DEFAULT_CLASSES,
            )
            self.assertEqual(thresholds, {name: 0.2 for name in DEFAULT_CLASSES})
            report["public_test_opened_by_this_run"] = True
            threshold_report.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unopened"):
                load_frozen_thresholds(
                    threshold_report, expected_sha256=sha(threshold_report),
                    model_sha256=sha(model), dataset_yaml=yaml,
                    dataset_report=dataset_report, class_names=DEFAULT_CLASSES,
                )

    def test_frozen_test_uses_exact_thresholds_and_never_qualifies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "images" / "test"
            label_dir = root / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            Image.new("RGB", (100, 100), "black").save(image_dir / "frame.jpg")
            (label_dir / "frame.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            yaml = root / "dataset.yaml"
            dataset_report = root / "report.json"
            thresholds_path = root / "thresholds.json"
            yaml.write_text("names: {}\n", encoding="utf-8")
            dataset_report.write_text("{}\n", encoding="utf-8")
            thresholds_path.write_text("{}\n", encoding="utf-8")
            thresholds = {name: 0.5 for name in DEFAULT_CLASSES}
            report, records = evaluate_frozen_test(
                _Backend(), root, class_names=DEFAULT_CLASSES,
                thresholds=thresholds, threshold_report=thresholds_path,
                threshold_report_sha256=sha(thresholds_path), dataset_yaml=yaml,
                dataset_report=dataset_report, progress_every=0,
            )
        self.assertEqual(report["micro"]["tp"], 1)
        self.assertEqual(report["micro"]["fp"], 1)
        self.assertTrue(report["public_test_opened"])
        self.assertTrue(report["threshold_source"]["post_test_tuning_prohibited"])
        self.assertFalse(report["qualification_updated"])
        self.assertFalse(report["motion_authorized"])
        self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()
