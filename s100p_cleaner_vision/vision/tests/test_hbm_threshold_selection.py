import unittest

from cleaner_vision.hbm_threshold_selection import select_threshold


class HbmThresholdSelectionTests(unittest.TestCase):
    def test_selects_worst_domain_f1_subject_to_recall(self) -> None:
        truth = {"a.jpg": [(0.0, 0.0, 10.0, 10.0)]}
        domains = [
            {
                "name": "one",
                "truth": truth,
                "predictions": [
                    {"image_id": "a.jpg", "score": 0.8, "bbox_xyxy": [0, 0, 10, 10]},
                    {"image_id": "a.jpg", "score": 0.2, "bbox_xyxy": [20, 20, 30, 30]},
                ],
            },
            {
                "name": "two",
                "truth": truth,
                "predictions": [
                    {"image_id": "a.jpg", "score": 0.6, "bbox_xyxy": [0, 0, 10, 10]},
                ],
            },
        ]
        report = select_threshold(
            domains, thresholds=[0.1, 0.5, 0.7], minimum_recall=1.0
        )
        self.assertTrue(report["recall_constraint_satisfied"])
        self.assertEqual(report["selected"]["threshold"], 0.5)
        self.assertEqual(report["best_unconstrained"]["threshold"], 0.5)

    def test_reports_unsatisfied_constraint_without_false_claim(self) -> None:
        report = select_threshold(
            [{"name": "empty", "truth": {"a": [(0, 0, 1, 1)]}, "predictions": []}],
            thresholds=[0.1], minimum_recall=0.5,
        )
        self.assertFalse(report["recall_constraint_satisfied"])
        self.assertFalse(report["selected"]["recall_constraint_met"])


if __name__ == "__main__":
    unittest.main()
