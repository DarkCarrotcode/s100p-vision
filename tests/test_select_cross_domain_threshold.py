from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from tools.select_cross_domain_threshold import (
    domain_input_lock,
    score_threshold,
    select_threshold,
)


class CrossDomainThresholdSelectionTests(unittest.TestCase):
    def test_prefers_balanced_threshold_over_better_macro(self) -> None:
        curve = [
            {
                "confidence": 0.20,
                "domains": {},
                "aggregate": score_threshold({
                    "taco": {"precision": 0.75, "recall": 0.70, "f1": 0.72},
                    "rolid": {"precision": 0.70, "recall": 0.68, "f1": 0.69},
                }),
            },
            {
                "confidence": 0.30,
                "domains": {},
                "aggregate": score_threshold({
                    "taco": {"precision": 0.99, "recall": 0.90, "f1": 0.94},
                    "rolid": {"precision": 0.60, "recall": 0.50, "f1": 0.55},
                }),
            },
        ]
        selected, _ = select_threshold(curve, target_recall=0.50)
        self.assertEqual(selected["confidence"], 0.20)

    def test_recall_constraint_is_applied_to_every_domain(self) -> None:
        curve = [
            {
                "confidence": 0.10,
                "domains": {},
                "aggregate": score_threshold({
                    "a": {"precision": 0.40, "recall": 0.80, "f1": 0.53},
                    "b": {"precision": 0.45, "recall": 0.75, "f1": 0.56},
                }),
            },
            {
                "confidence": 0.20,
                "domains": {},
                "aggregate": score_threshold({
                    "a": {"precision": 0.80, "recall": 0.65, "f1": 0.72},
                    "b": {"precision": 0.80, "recall": 0.49, "f1": 0.61},
                }),
            },
        ]
        selected, rule = select_threshold(curve, target_recall=0.50)
        self.assertEqual(selected["confidence"], 0.10)
        self.assertIn("every domain", rule)

    def test_domain_input_lock_binds_dataset_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "dataset.yaml").write_text("names: [litter]\n", encoding="utf-8")

            record = domain_input_lock(root.resolve())

            self.assertEqual(record["root"], str(root.resolve()))
            self.assertEqual(len(record["dataset_yaml_sha256"] or ""), 64)


if __name__ == "__main__":
    unittest.main()
