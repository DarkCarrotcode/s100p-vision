import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.model_set import verify_candidate_model_set


class ModelSetTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "candidate host artifacts use Windows paths")
    def test_repository_candidate_artifacts_match_bound_hashes(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for name in ("candidate_model_set_v1.json", "candidate_model_set_v2.json"):
            with self.subTest(manifest=name):
                report = verify_candidate_model_set(
                    root / "config" / name,
                    require_artifacts=True,
                )
                self.assertTrue(report["all_artifacts_verified"])
                self.assertFalse(report["deployment_eligible"])
                self.assertFalse(report["motion_authorized"])
                self.assertTrue(report["remaining_gates"])
                self.assertEqual(
                    {row["role"] for row in report["optional_manifests"]},
                    {"leaf_coverage", "surface_context", "road_hazard_research"},
                )
                self.assertTrue(all(row["disabled"] for row in report["optional_manifests"]))

    def test_v2_registers_yolo11s_without_false_recall_qualification(self) -> None:
        root = Path(__file__).resolve().parents[1]
        payload = json.loads(
            (root / "config" / "candidate_model_set_v2.json").read_text(
                encoding="utf-8"
            )
        )
        search = next(row for row in payload["models"] if row["role"] == "search")
        self.assertEqual(search["s100p_hbm"]["validation_threshold"], 0.146)
        held_out = search["s100p_hbm"]["held_out_test"]
        self.assertFalse(held_out["gate_satisfied"])
        self.assertFalse(held_out["test_used_for_retuning"])
        self.assertLess(held_out["taco_recall"], held_out["minimum_recall_gate"])
        self.assertLess(held_out["rolid_recall"], held_out["minimum_recall_gate"])
        self.assertEqual(
            payload["scheduler_hypothesis"]["implementation"],
            "cleaner_vision.multi_camera_scheduler.MultiCameraComputeScheduler",
        )
        schedule = payload["scheduler_hypothesis"]
        self.assertEqual(
            sum(schedule["nominal_obstacle_fps"].values())
            + sum(schedule["nominal_search_fps"].values()),
            24.0,
        )
        speed_policy = schedule["speed_policy"]
        self.assertEqual(speed_policy["perception_motion_gate_maximum_mps"], 0.8)
        self.assertIn(
            "not a motion-safe speed claim",
            speed_policy["maximum_supported_speed_mps_semantics"],
        )
        self.assertTrue(all(value is False for value in payload["qualification"].values()))

    def test_optional_candidate_cannot_claim_qualification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for index, role in enumerate(("obstacle", "search", "refine", "surface")):
                artifact = root / f"{role}.onnx"
                content = f"model-{index}".encode()
                artifact.write_bytes(content)
                models.append({
                    "role": role,
                    "host_source": str(artifact),
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                })
            optional = root / "optional.json"
            optional.write_text(json.dumps({
                "schema": "cleaner.vision-optional-model-candidate/1.0",
                "role": "research",
                "qualification": {"motion_authorized": True},
            }), encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema": "cleaner.vision-candidate-model-set/1.0",
                "status": "candidates_not_deployable",
                "models": models,
                "optional_candidates": [{
                    "role": "research",
                    "manifest": optional.name,
                    "activation": "disabled_until_validated",
                }],
                "qualification": {"board": False},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "claims an unverified qualification"):
                verify_candidate_model_set(manifest, require_artifacts=True)

    def test_tampered_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for index, role in enumerate(("obstacle", "search", "refine", "surface")):
                artifact = root / f"{role}.onnx"
                content = f"model-{index}".encode()
                artifact.write_bytes(content)
                models.append({
                    "role": role,
                    "host_source": str(artifact),
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                })
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema": "cleaner.vision-candidate-model-set/1.0",
                "status": "candidates_not_deployable",
                "models": models,
                "qualification": {"board": False},
            }), encoding="utf-8")
            (root / "search.onnx").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "search"):
                verify_candidate_model_set(manifest, require_artifacts=True)


if __name__ == "__main__":
    unittest.main()
