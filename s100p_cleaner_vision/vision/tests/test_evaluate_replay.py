from __future__ import annotations

import unittest

from cleaner_vision.evaluate_replay import percentile


class EvaluateReplayTests(unittest.TestCase):
    def test_percentile_interpolates(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0], 0.5), 2.0)
        self.assertAlmostEqual(percentile([1.0, 3.0], 0.95), 2.9)

    def test_empty_percentile_is_none(self) -> None:
        self.assertIsNone(percentile([], 0.95))


if __name__ == "__main__":
    unittest.main()

