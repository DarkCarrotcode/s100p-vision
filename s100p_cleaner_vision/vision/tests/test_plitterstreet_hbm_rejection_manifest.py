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


class PlitterstreetHbmRejectionManifestTests(unittest.TestCase):
    def test_failed_validation_is_hash_bound_and_cannot_enter_runtime(self) -> None:
        manifest = json.loads(
            (ROOT / "config" / "plitterstreet_candidate_hbm_candidate_v1.json").read_text(
                encoding="utf-8"
            )
        )
        validation = manifest["hbm_validation"]
        report_path = ROOT / validation["validation_evidence"]
        predictions_path = ROOT / validation["predictions_evidence"]
        smoke = manifest["single_image_smoke_with_active_qwen"]
        smoke_path = ROOT / smoke["evidence"]

        self.assertEqual(sha256(report_path), validation["validation_evidence_sha256"])
        self.assertEqual(sha256(predictions_path), validation["predictions_evidence_sha256"])
        self.assertEqual(sha256(smoke_path), smoke["evidence_sha256"])

        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["model"]["sha256"], manifest["hbm"]["sha256"])
        self.assertEqual(
            report["micro_at_selected_class_thresholds"],
            validation["micro_at_diagnostic_class_thresholds"],
        )
        self.assertFalse(report["all_recall_constraints_met"])
        self.assertFalse(report["public_test_opened_by_this_run"])
        self.assertFalse(validation["public_test_opened_by_hbm_run"])

        decision = manifest["decision"]
        for key in (
            "active_service_registered",
            "scheduled_in_flat_ground_pipeline",
            "test_evaluation_allowed",
            "map_write_allowed",
            "bin_obstacle_write_allowed",
            "cleaning_target_promotion_allowed",
            "target_vehicle_qualified",
            "deployment_eligible",
            "motion_authorized",
        ):
            self.assertIs(decision[key], False, key)


if __name__ == "__main__":
    unittest.main()
