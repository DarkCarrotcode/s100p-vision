from __future__ import annotations

import unittest

from tools.prepare_calibration_subset import evenly_spaced_indices, parse_source


class CalibrationSubsetTests(unittest.TestCase):
    def test_evenly_spaced_indices_include_endpoints(self) -> None:
        self.assertEqual(evenly_spaced_indices(10, 4), [0, 3, 6, 9])
        self.assertEqual(evenly_spaced_indices(3, 9), [0, 1, 2])

    def test_source_parser(self) -> None:
        name, path = parse_source("taco=data/taco/images/train")
        self.assertEqual(name, "taco")
        self.assertTrue(path.is_absolute())


if __name__ == "__main__":
    unittest.main()
