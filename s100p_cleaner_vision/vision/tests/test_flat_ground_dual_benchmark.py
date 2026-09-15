from pathlib import Path
import unittest
from unittest.mock import patch

from cleaner_vision.flat_ground_dual_benchmark import benchmark_dual


class _Backend:
    def predict(self, _image):
        return [], {"preprocess": 1.0, "inference": 2.0, "postprocess": 1.0, "total": 4.0}


class _TwoJobBackend(_Backend):
    hbm_jobs_per_prediction = 2


class FlatGroundDualBenchmarkTests(unittest.TestCase):
    @patch("cleaner_vision.flat_ground_dual_benchmark.find_processes")
    @patch("cleaner_vision.flat_ground_dual_benchmark.sample_board_resources")
    def test_reports_two_jobs_per_cycle_and_no_motion(self, resources, processes) -> None:
        resources.side_effect = [{"when": "before"}, {"when": "after"}]
        processes.side_effect = [{"cleaner-ai": [1]}, {"cleaner-ai": [1]}]
        report = benchmark_dual(
            _Backend(), _Backend(), litter_image=Path("litter.jpg"),
            obstacle_image=Path("obstacle.jpg"), warmup=1, iterations=3,
            required_processes=("cleaner-ai",),
        )
        self.assertEqual(report["model_jobs"], 6)
        self.assertEqual(report["cycle_total_ms"]["count"], 3)
        self.assertTrue(report["process_presence"]["present_before_and_after"])
        self.assertFalse(report["motion_authorized"])

    @patch("cleaner_vision.flat_ground_dual_benchmark.find_processes")
    @patch("cleaner_vision.flat_ground_dual_benchmark.sample_board_resources")
    def test_fused_obstacle_role_accounts_for_three_hbm_jobs_per_cycle(
        self, resources, processes
    ) -> None:
        resources.side_effect = [{}, {}]
        processes.side_effect = [{}, {}]
        report = benchmark_dual(
            _Backend(), _TwoJobBackend(), litter_image=Path("litter.jpg"),
            obstacle_image=Path("obstacle.jpg"), warmup=0, iterations=4,
            required_processes=(),
        )
        self.assertEqual(report["model_jobs"], 12)
        self.assertEqual(report["obstacle_hbm_jobs_per_prediction"], 2)


if __name__ == "__main__":
    unittest.main()
