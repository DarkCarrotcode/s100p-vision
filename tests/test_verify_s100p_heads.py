from __future__ import annotations

import unittest

import numpy as np

from tools.verify_s100p_heads import compare, resolve_image_shape


class S100PHeadVerificationTests(unittest.TestCase):
    def test_comparison_rejects_shape_mismatch(self) -> None:
        result = compare(np.zeros((1, 2)), np.zeros((2, 1)))
        self.assertFalse(result["passed"])

    def test_comparison_accepts_small_numeric_delta(self) -> None:
        result = compare(np.zeros((2, 2)), np.full((2, 2), 1e-5))
        self.assertTrue(result["passed"])

    def test_rectangular_and_legacy_square_shapes(self) -> None:
        self.assertEqual(resolve_image_shape(640, None, None), (640, 640))
        self.assertEqual(resolve_image_shape(640, 384, 1024), (384, 1024))

    def test_rectangular_shape_requires_pair_and_stride_alignment(self) -> None:
        with self.assertRaisesRegex(ValueError, "supplied together"):
            resolve_image_shape(640, 384, None)
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            resolve_image_shape(640, 385, 1024)


if __name__ == "__main__":
    unittest.main()
