from __future__ import annotations

import unittest

import numpy as np

from tools.evaluate_goose_leaf_teacher import binary_counts, evaluation_context, metrics


class GooseTeacherEvaluationTests(unittest.TestCase):
    def test_binary_pixel_metrics(self) -> None:
        truth = np.asarray([[1, 1], [0, 0]], dtype=bool)
        prediction = np.asarray([[1, 0], [1, 0]], dtype=bool)
        tp, fp, fn, tn = binary_counts(truth, prediction)
        self.assertEqual((tp, fp, fn, tn), (1, 1, 1, 1))
        result = metrics(tp, fp, fn)
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["iou"], 1 / 3)

    def test_validation_context_is_not_mislabeled_as_training(self) -> None:
        label, warning = evaluation_context("validation")
        self.assertIn("validation", label.lower())
        self.assertIn("independent", warning.lower())
        self.assertIn("not a dataset-wide", warning.lower())


if __name__ == "__main__":
    unittest.main()
