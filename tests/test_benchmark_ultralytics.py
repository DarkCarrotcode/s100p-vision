import unittest

from tools.benchmark_ultralytics import class_values


class FakeMetric:
    ap_class_index = [0]

    def class_result(self, index):
        self.requested = index
        return 0.8, 0.7, 0.6, 0.5


class BenchmarkHelpersTests(unittest.TestCase):
    def test_class_values_returns_metric_values(self):
        self.assertEqual(
            class_values(FakeMetric(), 0),
            {"precision": 0.8, "recall": 0.7, "map50": 0.6, "map50_95": 0.5},
        )

    def test_class_values_returns_zeros_for_missing_class(self):
        self.assertEqual(class_values(FakeMetric(), 2)["map50"], 0.0)


if __name__ == "__main__":
    unittest.main()
