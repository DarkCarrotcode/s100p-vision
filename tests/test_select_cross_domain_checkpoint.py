import unittest
from pathlib import Path
import tempfile

from tools.select_cross_domain_checkpoint import (
    build_selection_report,
    discover_candidates,
    domain_summary,
    select_candidate,
    select_with_strict_baseline,
)


class CrossDomainSelectionTests(unittest.TestCase):
    def test_selects_balanced_checkpoint_over_better_macro_with_collapsed_domain(self):
        collapsed_domains = {"a": {"map50_95": 0.90}, "b": {"map50_95": 0.10}}
        balanced_domains = {"a": {"map50_95": 0.40}, "b": {"map50_95": 0.35}}
        candidates = [
            {"model": "collapsed.pt", "aggregate": domain_summary(collapsed_domains)},
            {"model": "balanced.pt", "aggregate": domain_summary(balanced_domains)},
        ]
        self.assertEqual(select_candidate(candidates)["model"], "balanced.pt")

    def test_report_binds_validation_domains_and_selected_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            taco = root / "taco.yaml"
            rolid = root / "rolid.yaml"
            taco.write_text("names: [litter]\n", encoding="utf-8")
            rolid.write_text("names: [litter]\n", encoding="utf-8")
            candidate = {
                "model": "epoch4.pt",
                "sha256": "a" * 64,
                "domains": {
                    "taco": {"map50_95": 0.2},
                    "rolid": {"map50_95": 0.3},
                },
                "aggregate": {
                    "minimum_map50_95": 0.2,
                    "harmonic_mean_map50_95": 0.24,
                    "macro_mean_map50_95": 0.25,
                },
            }

            report = build_selection_report(
                [candidate], {"taco": taco.resolve(), "rolid": rolid.resolve()}
            )

            self.assertEqual(
                report["schema"], "sanitation-cross-domain-checkpoint-selection/1"
            )
            self.assertEqual(report["selection_split"], "val")
            self.assertEqual(report["selected_sha256"], "a" * 64)
            self.assertTrue(
                report["domain_inputs"]["taco"]["dataset_yaml_sha256"]
            )
            self.assertFalse(
                report["qualification"]["authorized_for_autonomous_cleaning"]
            )

    def test_strict_baseline_is_retained_when_primary_score_only_ties(self):
        baseline = {
            "model": "baseline.pt",
            "aggregate": {
                "minimum_map50_95": 0.2,
                "harmonic_mean_map50_95": 0.21,
                "macro_mean_map50_95": 0.22,
            },
        }
        tied_challenger = {
            "model": "challenger.pt",
            "aggregate": {
                "minimum_map50_95": 0.2,
                "harmonic_mean_map50_95": 0.3,
                "macro_mean_map50_95": 0.4,
            },
        }

        selected, comparison = select_with_strict_baseline(
            [baseline, tied_challenger], "baseline.pt"
        )

        self.assertEqual(selected["model"], "baseline.pt")
        self.assertTrue(comparison["baseline_retained"])
        self.assertFalse(comparison["strict_primary_improvement"])

    def test_strict_baseline_is_replaced_on_primary_improvement(self):
        baseline = {
            "model": "baseline.pt",
            "aggregate": {
                "minimum_map50_95": 0.2,
                "harmonic_mean_map50_95": 0.3,
                "macro_mean_map50_95": 0.4,
            },
        }
        improved = {
            "model": "improved.pt",
            "aggregate": {
                "minimum_map50_95": 0.200001,
                "harmonic_mean_map50_95": 0.21,
                "macro_mean_map50_95": 0.22,
            },
        }

        selected, comparison = select_with_strict_baseline(
            [baseline, improved], "baseline.pt"
        )

        self.assertEqual(selected["model"], "improved.pt")
        self.assertFalse(comparison["baseline_retained"])
        self.assertTrue(comparison["strict_primary_improvement"])

    def test_candidate_directory_uses_numeric_epochs_and_excludes_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("epoch10.pt", "epoch2.pt", "best.pt", "last.pt", "epochx.pt"):
                (root / name).write_bytes(b"checkpoint")

            found = discover_candidates(None, root)

            self.assertEqual([path.name for path in found], ["epoch2.pt", "epoch10.pt"])

    def test_candidate_discovery_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            discover_candidates(None, None)


if __name__ == "__main__":
    unittest.main()
