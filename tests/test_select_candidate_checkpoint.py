import unittest

from tools.select_candidate_checkpoint import EXPECTED_CLASSES, select_candidate, summarize_classes


def metrics(map50_values, recalls=(0.5, 0.5, 0.5, 0.5)):
    return {
        name: {
            "precision": 0.5,
            "recall": recalls[index],
            "map50": map50_values[index],
            "map50_95": map50_values[index] / 2,
        }
        for index, name in enumerate(EXPECTED_CLASSES)
    }


class CandidateCheckpointSelectionTests(unittest.TestCase):
    def test_balanced_checkpoint_beats_higher_macro_with_collapsed_class(self):
        collapsed_classes = metrics((0.9, 0.9, 0.9, 0.1))
        balanced_classes = metrics((0.5, 0.5, 0.5, 0.5))
        candidates = [
            {
                "model": "collapsed.pt",
                "classes": collapsed_classes,
                "aggregate": summarize_classes(collapsed_classes),
                "overall": {"map50_95": 0.5},
            },
            {
                "model": "balanced.pt",
                "classes": balanced_classes,
                "aggregate": summarize_classes(balanced_classes),
                "overall": {"map50_95": 0.4},
            },
        ]
        self.assertEqual(select_candidate(candidates)["model"], "balanced.pt")

    def test_rejects_missing_safe_runtime_class(self):
        values = metrics((0.5, 0.5, 0.5, 0.5))
        del values["bin"]
        with self.assertRaisesRegex(ValueError, "classes must be exactly"):
            summarize_classes(values)


if __name__ == "__main__":
    unittest.main()
