import unittest

from cleaner_vision.hbm_coco_dynamic_evaluation import evaluate_thresholds


class COCODynamicEvaluationTests(unittest.TestCase):
    def test_threshold_sweep_matches_dynamic_truth_class_agnostically(self) -> None:
        truth = [
            {"class_id": 1, "bbox": (0.0, 0.0, 10.0, 10.0)},
            {"class_id": 0, "bbox": (20.0, 20.0, 30.0, 30.0)},
        ]
        predictions = [
            {"class_id": 0, "class_name": "person", "score": 0.8,
             "bbox": (0.0, 0.0, 10.0, 10.0)},
            {"class_id": 1, "class_name": "vehicle", "score": 0.2,
             "bbox": (40.0, 40.0, 50.0, 50.0)},
        ]
        low, high = evaluate_thresholds([(truth, predictions)], (0.1, 0.5))
        self.assertEqual((low["tp"], low["fp"], low["fn"]), (1, 1, 0))
        self.assertEqual((high["tp"], high["fp"], high["fn"]), (1, 0, 0))
        self.assertEqual(high["f1"], 1.0)

    def test_invalid_threshold_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_thresholds([], (0.0,))


if __name__ == "__main__":
    unittest.main()
