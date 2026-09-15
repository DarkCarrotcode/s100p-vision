import unittest

from cleaner_vision.hbm_frozen_threshold_evaluation import resolve_frozen_threshold


class FrozenThresholdEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.selection = {
            "schema": "cleaner.vision-cross-domain-threshold-selection/1.0",
            "selection_split_policy": "validation_only_test_never_used_for_selection",
            "selected": {"threshold": 0.005},
            "best_unconstrained": {"threshold": 0.072},
        }

    def test_can_freeze_search_or_promotion_operating_point(self) -> None:
        self.assertEqual(resolve_frozen_threshold(self.selection, "selected"), 0.005)
        self.assertEqual(
            resolve_frozen_threshold(self.selection, "best_unconstrained"), 0.072
        )

    def test_rejects_non_validation_selection(self) -> None:
        self.selection["selection_split_policy"] = "test_tuned"
        with self.assertRaisesRegex(ValueError, "validation-only"):
            resolve_frozen_threshold(self.selection, "best_unconstrained")


if __name__ == "__main__":
    unittest.main()
