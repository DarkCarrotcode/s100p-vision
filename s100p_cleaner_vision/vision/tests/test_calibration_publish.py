import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.calibration_publish import (
    build_cleaner_ground_calibration,
    publish_cleaner_ground_calibration,
)


def _files(root: Path, scope="target_vehicle"):
    camera = {
        "width": 640, "height": 480, "fx": 500.0, "fy": 500.0,
        "cx": 320.0, "cy": 240.0, "camera_height_m": 1.0,
        "pitch_down_deg": 45.0, "max_ground_range_m": 10.0,
        "rotation_camera_to_vehicle": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
        "translation_camera_to_vehicle_m": [0.2, 0.0, 1.0],
    }
    errors = [0.01, 0.02, 0.03, 0.04]
    report = {
        "schema": "sanitation-camera-ground-calibration/1",
        "qualified": True,
        "evidence_scope": scope,
        "camera": camera,
        "checks": {"a": True, "b": True},
        "validation": {
            "ground_error_m": {"rmse": 0.03, "p95": 0.04, "maximum": 0.04},
            "point_results": [
                {"point_id": str(index), "ground_error_m": value}
                for index, value in enumerate(errors)
            ],
        },
    }
    report_path = root / "report.json"
    report_bytes = json.dumps(report).encode()
    report_path.write_bytes(report_bytes)
    published = dict(camera)
    published["_calibration"] = {
        "schema": report["schema"], "qualified": True,
        "evidence_scope": scope,
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
    }
    camera_path = root / "camera.json"
    camera_path.write_text(json.dumps(published), encoding="utf-8")
    return report_path, camera_path


class CalibrationPublishTests(unittest.TestCase):
    def test_target_vehicle_report_publishes_loadable_strict_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, camera = _files(root)
            output = root / "cleaner.json"
            result = publish_cleaner_ground_calibration(
                report, camera, output, source_name="front-camera-install-v1"
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["protocol"], "cleaner.camera-ground-calibration/1.0")
        self.assertEqual(result.validation_points, 4)
        self.assertAlmostEqual(result.validation_mean_error_m, 0.025)
        self.assertIn("report_sha256=", result.source_name)

    def test_synthetic_scope_and_report_hash_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, camera = _files(root, "synthetic")
            with self.assertRaisesRegex(ValueError, "target_vehicle"):
                build_cleaner_ground_calibration(report, camera, source_name="test")
            report, camera = _files(root)
            payload = json.loads(camera.read_text(encoding="utf-8"))
            payload["_calibration"]["report_sha256"] = "0" * 64
            camera.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "report hash"):
                build_cleaner_ground_calibration(report, camera, source_name="test")

    def test_output_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, camera = _files(root)
            output = root / "cleaner.json"
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                publish_cleaner_ground_calibration(
                    report, camera, output, source_name="test"
                )


if __name__ == "__main__":
    unittest.main()
