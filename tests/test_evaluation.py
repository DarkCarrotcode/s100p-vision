import unittest

from sanitation_vision.evaluation import evaluate_records


class EvaluationTests(unittest.TestCase):
    def test_tp_fp_fn(self):
        gt = [
            {"image_id": "a", "label": "leaf", "bbox_xyxy": [0, 0, 10, 10]},
            {"image_id": "a", "label": "plastic", "bbox_xyxy": [20, 20, 30, 30]},
        ]
        pred = [
            {"image_id": "a", "label": "leaf", "bbox_xyxy": [0, 0, 10, 10], "score": 0.9},
            {"image_id": "a", "label": "leaf", "bbox_xyxy": [40, 40, 50, 50], "score": 0.8},
        ]
        result = evaluate_records(gt, pred)
        self.assertEqual(result["micro"]["tp"], 1)
        self.assertEqual(result["micro"]["fp"], 1)
        self.assertEqual(result["micro"]["fn"], 1)


if __name__ == "__main__":
    unittest.main()
