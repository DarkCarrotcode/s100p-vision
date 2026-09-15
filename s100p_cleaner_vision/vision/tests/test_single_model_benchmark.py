from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cleaner_vision.protocol import ModelInfo
from cleaner_vision.single_model_benchmark import run_single_model_benchmark


@dataclass(frozen=True)
class _Detection:
    class_id: int = 0
    class_name: str = "litter"
    score: float = 0.8
    bbox_xyxy_px: tuple[float, float, float, float] = (1.0, 2.0, 3.0, 4.0)
    polygon_xy_px: tuple[tuple[float, float], ...] = ()


class _Detector:
    @staticmethod
    def runtime_contract():
        return {"schema": "sanitation-s100p-hbm-runtime-contract/1"}


class _Backend:
    model_info = ModelInfo("candidate", "test", 640, 640, "test-hbm", "a" * 64)
    _detector = _Detector()

    def predict(self, _image):
        return [_Detection()], {
            "preprocess": 2.0,
            "inference": 3.0,
            "postprocess": 1.0,
            "total": 6.0,
        }


class SingleModelBenchmarkTests(unittest.TestCase):
    @patch("cleaner_vision.single_model_benchmark.find_processes")
    @patch("cleaner_vision.single_model_benchmark.sample_board_resources")
    def test_reports_split_timing_predictions_and_fail_closed_scope(
        self, resources, processes
    ) -> None:
        resources.side_effect = [{"sample": "before"}, {"sample": "after"}]
        processes.side_effect = [
            {"cleaner-ai": [12]},
            {"cleaner-ai": [12]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.jpg"
            image.write_bytes(b"frame")
            report = run_single_model_benchmark(
                _Backend(), [image], warmup=1, iterations=3,
                required_processes=("cleaner-ai",),
            )

        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["timing_ms"]["inference"]["count"], 3)
        self.assertEqual(report["timing_ms"]["inference"]["mean_ms"], 3.0)
        self.assertEqual(report["warmup"]["count"], 1)
        self.assertEqual(len(report["first_pass_predictions"]), 1)
        self.assertTrue(report["process_presence"]["present_before_and_after"])
        self.assertFalse(report["qualification_updated"])
        self.assertFalse(report["motion_authorized"])

    def test_rejects_empty_images_and_invalid_iteration_counts(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            run_single_model_benchmark(_Backend(), [], warmup=0, iterations=1)
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "frame.jpg"
            image.write_bytes(b"frame")
            with self.assertRaisesRegex(ValueError, "iterations"):
                run_single_model_benchmark(_Backend(), [image], warmup=0, iterations=0)


if __name__ == "__main__":
    unittest.main()
