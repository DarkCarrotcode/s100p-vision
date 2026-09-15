import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.ground_localizer import (
    CalibratedGroundLocalizer,
    GroundCalibration,
)
from cleaner_vision.tracker import CandidateDetection
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.pose_buffer import PoseBuffer


def _calibration_payload(p95: float = 0.04, points: int = 8) -> dict:
    return {
        "protocol": "cleaner.camera-ground-calibration/1.0",
        "source_name": "synthetic_test_only",
        "camera": {
            "width": 640, "height": 480,
            "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0,
            "camera_height_m": 1.0, "pitch_down_deg": 45.0,
            "max_ground_range_m": 10.0,
        },
        "ground_plane": {
            "normal_vehicle_xyz": [0.0, 0.0, 1.0],
            "offset_m": 0.0, "confidence": 0.98,
            "source": "synthetic_flat_test",
        },
        "validation": {
            "mean_error_m": 0.02, "p95_error_m": p95,
            "max_error_m": max(p95, 0.08), "independent_points": points,
        },
    }


class GroundLocalizerTests(unittest.TestCase):
    def _load(self, directory: str, payload: dict) -> GroundCalibration:
        path = Path(directory) / "calibration.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return GroundCalibration.from_file(path)

    def test_projected_ground_point_uses_interpolated_map_pose(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            calibration = self._load(directory, _calibration_payload())
        poses = PoseBuffer()
        poses.add(1.0, Pose2D(10.0, 2.0, 0.0))
        poses.add(1.2, Pose2D(10.2, 2.0, 0.0))
        localizer = CalibratedGroundLocalizer(calibration, poses)
        result = localizer.locate(
            CandidateDetection(0, "litter", 0.95, (300.0, 300.0, 340.0, 400.0)),
            image_width=640, image_height=480,
            capture_monotonic_ns=1_100_000_000,
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.frame, "map")
        self.assertIn("pose_interpolated", result.method)
        self.assertGreater(result.x_m, 10.1)

    def test_resolution_and_missing_synchronized_pose_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            calibration = self._load(directory, _calibration_payload())
        localizer = CalibratedGroundLocalizer(calibration, PoseBuffer())
        candidate = CandidateDetection(0, "litter", 0.95, (300, 300, 340, 400))
        self.assertEqual(
            localizer.locate(candidate, image_width=1280, image_height=720,
                             capture_monotonic_ns=1_000_000_000).method,
            "calibration_resolution_mismatch",
        )
        self.assertEqual(
            localizer.locate(candidate, image_width=640, image_height=480,
                             capture_monotonic_ns=1_000_000_000).method,
            "synchronized_map_pose_unavailable",
        )

    def test_unqualified_calibration_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "P95"):
                self._load(directory, _calibration_payload(p95=0.4))
            with self.assertRaisesRegex(ValueError, "too few"):
                self._load(directory, _calibration_payload(points=3))

    def test_manually_constructed_calibration_cannot_bypass_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            calibration = self._load(directory, _calibration_payload())
        unsafe = GroundCalibration(
            camera=calibration.camera,
            ground_plane=calibration.ground_plane,
            source_name=calibration.source_name,
            source_sha256=calibration.source_sha256,
            validation_mean_error_m=0.10,
            validation_p95_error_m=0.20,
            validation_max_error_m=0.25,
            validation_points=8,
        )
        with self.assertRaisesRegex(ValueError, "P95"):
            CalibratedGroundLocalizer(unsafe, PoseBuffer())


if __name__ == "__main__":
    unittest.main()
