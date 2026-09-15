import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PlitterstreetHbmDefaultCandidatesManifestTests(unittest.TestCase):
    def test_evidence_is_hash_bound_and_candidates_cannot_enter_runtime(self) -> None:
        manifest = json.loads(
            (ROOT / "config" / "plitterstreet_hbm_default_candidates_v2.json").read_text(
                encoding="utf-8"
            )
        )

        for size in ("640", "960"):
            candidate = manifest["candidates"][size]
            validation = candidate["validation"]
            test = candidate["frozen_test"]

            for section in (validation, test):
                self.assertEqual(sha256(ROOT / section["report"]), section["report_sha256"])
                self.assertEqual(
                    sha256(ROOT / section["predictions"]), section["predictions_sha256"]
                )

            validation_report = json.loads(
                (ROOT / validation["report"]).read_text(encoding="utf-8")
            )
            test_report = json.loads((ROOT / test["report"]).read_text(encoding="utf-8"))

            self.assertEqual(validation_report["model"]["sha256"], candidate["hbm_sha256"])
            self.assertEqual(test_report["model"]["sha256"], candidate["hbm_sha256"])
            self.assertTrue(validation_report["all_recall_constraints_met"])
            self.assertFalse(validation_report["public_test_opened_by_this_run"])
            self.assertTrue(test_report["public_test_opened"])
            self.assertTrue(test_report["threshold_source"]["post_test_tuning_prohibited"])
            self.assertEqual(test_report["threshold_source"]["sha256"], validation["report_sha256"])
            self.assertEqual(test_report["micro"], test["micro"])
            self.assertFalse(test_report["qualification_updated"])
            self.assertFalse(test_report["authorized_for_autonomous_cleaning"])
            self.assertFalse(test_report["motion_authorized"])

        benchmark = manifest["candidates"]["960"]["active_qwen_benchmark"]
        self.assertEqual(sha256(ROOT / benchmark["evidence"]), benchmark["evidence_sha256"])
        benchmark_report = json.loads(
            (ROOT / benchmark["evidence"]).read_text(encoding="utf-8")
        )
        self.assertTrue(benchmark_report["process_presence"]["present_before_and_after"])
        self.assertFalse(benchmark_report["qualification_updated"])
        self.assertFalse(benchmark_report["motion_authorized"])

        self.assertGreater(
            manifest["candidates"]["960"]["frozen_test"]["micro"]["f1"],
            manifest["candidates"]["640"]["frozen_test"]["micro"]["f1"],
        )
        policy = manifest["flat_ground_runtime_policy"]
        self.assertTrue(policy["obstacle_pipeline_unchanged"])
        self.assertFalse(policy["complex_surface_semantics_required"])
        self.assertFalse(policy["run_960_continuously"])
        self.assertFalse(policy["run_960_as_optional_low_rate_refinement"])

        for key, value in manifest["decision"].items():
            self.assertIs(value, False, key)


if __name__ == "__main__":
    unittest.main()
