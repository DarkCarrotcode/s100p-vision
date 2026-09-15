from __future__ import annotations

import importlib.util
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cleaner_vision.ground_extrinsics_calibration import (
    INPUT_SCHEMA,
    GroundControlPoint,
    calibrate_ground_extrinsics,
    parse_ground_point,
    run_calibration,
)
from cleaner_vision.vendor_runtime.geometry import CameraModel


HAS_CV2 = importlib.util.find_spec("cv2") is not None
FIT_XY = [
    (2.0, -0.8), (2.0, 0.8), (3.5, -1.2), (3.5, 1.2),
    (5.0, -1.5), (5.0, 0.0), (5.0, 1.5), (7.0, -1.0),
    (7.0, 1.0), (9.0, 0.0),
]
VALIDATION_XY = [
    (2.5, -0.3), (2.8, 0.5), (4.2, -0.6), (6.0, 0.7), (8.0, -0.4),
]


def _cameras() -> tuple[CameraModel, CameraModel]:
    intrinsics = CameraModel(
        1280, 720, 820.0, 815.0, 640.0, 360.0, 1.0, 20.0, 20.0
    )
    base = CameraModel(
        1280, 720, 820.0, 815.0, 640.0, 360.0, 1.1, 24.0, 20.0
    )
    base_rotation, _ = base.extrinsics()
    yaw = math.radians(4.0)
    yaw_rotation = np.asarray([
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation = yaw_rotation @ base_rotation
    truth = CameraModel(
        1280, 720, 820.0, 815.0, 640.0, 360.0, 1.1, 24.0, 20.0,
        tuple(tuple(float(item) for item in row) for row in rotation),
        (0.25, 0.08, 1.10),
    )
    truth.validate()
    return intrinsics, truth


def _points(
    camera: CameraModel, coordinates: list[tuple[float, float]], prefix: str
) -> list[GroundControlPoint]:
    result = []
    for index, ground in enumerate(coordinates):
        pixel = camera.vehicle_ground_to_pixel(*ground)
        assert pixel is not None
        result.append(GroundControlPoint(f"{prefix}-{index:02d}", pixel, ground))
    return result


def _row(point: GroundControlPoint) -> dict:
    return {
        "point_id": point.point_id,
        "pixel_uv": list(point.pixel_uv),
        "vehicle_xy_m": list(point.vehicle_xy_m),
    }


def _write_rectification(
    directory: Path, intrinsics: CameraModel, *, camera_id: str = "front"
) -> tuple[Path, str]:
    matrix = [
        [intrinsics.fx, 0.0, intrinsics.cx],
        [0.0, intrinsics.fy, intrinsics.cy],
        [0.0, 0.0, 1.0],
    ]
    payload = {
        "protocol": "cleaner.camera-rectification/1.0",
        "camera_id": camera_id,
        "lens_model": "brown_conrady",
        "source_image_size": [intrinsics.width, intrinsics.height],
        "rectified_image_size": [intrinsics.width, intrinsics.height],
        "camera_matrix": matrix,
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rectified_camera_matrix": matrix,
        "rectification_rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "calibration": {
            "source": "target-camera-checkerboard-test",
            "dataset_sha256": "e" * 64,
            "calibration_images": 20,
            "independent_validation_views": 8,
            "training_rms_px": 0.1,
            "validation_mean_px": 0.1,
            "validation_p95_px": 0.2,
            "validation_max_px": 0.3,
            "image_coverage_x": 0.9,
            "image_coverage_y": 0.9,
        },
        "qualification": {"passed": True, "reviewer": "unit-test"},
    }
    path = directory / "front.rectification.json"
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _input_payload(
    directory: Path,
    intrinsics: CameraModel,
    truth: CameraModel,
    *,
    evidence_scope: str,
    validation_pixel_offset: float = 0.0,
) -> dict:
    rectification, digest = _write_rectification(directory, intrinsics)
    return {
        "schema": INPUT_SCHEMA,
        "camera_id": "front",
        "evidence_scope": evidence_scope,
        "rectification_calibration": rectification.name,
        "rectification_calibration_sha256": digest,
        "max_ground_range_m": intrinsics.max_ground_range_m,
        "excluded_image_polygons": [],
        "calibration_points": [
            _row(point) for point in _points(truth, FIT_XY, "fit")
        ],
        "validation_points": [
            {
                **_row(point),
                "pixel_uv": [
                    point.pixel_uv[0] + validation_pixel_offset,
                    point.pixel_uv[1],
                ],
            }
            for point in _points(truth, VALIDATION_XY, "validation")
        ],
    }


class GroundExtrinsicsCalibrationTests(unittest.TestCase):
    def test_parser_is_strict_and_rejects_points_behind_vehicle(self) -> None:
        with self.assertRaisesRegex(ValueError, "fields"):
            parse_ground_point({
                "point_id": "p", "pixel_uv": [1, 2],
                "vehicle_xy_m": [2, 0], "unknown": True,
            })
        with self.assertRaisesRegex(ValueError, "forward"):
            parse_ground_point({
                "point_id": "p", "pixel_uv": [1, 2], "vehicle_xy_m": [0, 0],
            })

    def test_input_requires_hash_bound_matching_rectification(self) -> None:
        intrinsics, truth = _cameras()
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            payload = _input_payload(
                directory, intrinsics, truth, evidence_scope="synthetic"
            )
            source = directory / "points.json"
            payload["rectification_calibration_sha256"] = "0" * 64
            source.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                run_calibration(source, directory / "report.json", directory / "camera.json")
            rectification, digest = _write_rectification(
                directory, intrinsics, camera_id="front_left"
            )
            payload["rectification_calibration"] = rectification.name
            payload["rectification_calibration_sha256"] = digest
            source.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "camera_id"):
                run_calibration(source, directory / "report.json", directory / "camera.json")
            payload["unknown"] = True
            source.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fields"):
                run_calibration(source, directory / "report.json", directory / "camera.json")

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for real PnP calibration")
    def test_recovers_full_extrinsics_with_independent_validation(self) -> None:
        intrinsics, truth = _cameras()
        report = calibrate_ground_extrinsics(
            intrinsics,
            _points(truth, FIT_XY, "fit"),
            _points(truth, VALIDATION_XY, "validation"),
        )
        self.assertTrue(report["qualified"])
        self.assertTrue(all(type(value) is bool for value in report["checks"].values()))
        self.assertLess(report["validation"]["ground_error_m"]["p95"], 1e-5)
        origin = report["camera"]["translation_camera_to_vehicle_m"]
        for actual, expected in zip(origin, (0.25, 0.08, 1.10)):
            self.assertAlmostEqual(actual, expected, delta=1e-5)
        self.assertAlmostEqual(report["camera"]["pitch_down_deg"], 24.0, delta=1e-5)

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for real PnP calibration")
    def test_bad_held_out_points_write_report_but_never_camera(self) -> None:
        intrinsics, truth = _cameras()
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            payload = _input_payload(
                directory,
                intrinsics,
                truth,
                evidence_scope="target_vehicle",
                validation_pixel_offset=40.0,
            )
            source = directory / "points.json"
            report_path = directory / "report.json"
            camera_path = directory / "camera.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            report = run_calibration(source, report_path, camera_path)
            self.assertFalse(report["qualified"])
            self.assertFalse(report["deployment_eligible"])
            self.assertTrue(report_path.exists())
            self.assertFalse(camera_path.exists())
            self.assertFalse(report["map_write_allowed"])
            self.assertFalse(report["motion_authorized"])

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for real PnP calibration")
    def test_target_vehicle_pass_publishes_hash_bound_immutable_camera(self) -> None:
        intrinsics, truth = _cameras()
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            payload = _input_payload(
                directory, intrinsics, truth, evidence_scope="target_vehicle"
            )
            source = directory / "points.json"
            report_path = directory / "report.json"
            camera_path = directory / "camera.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            report = run_calibration(source, report_path, camera_path)
            self.assertTrue(report["deployment_eligible"])
            published = json.loads(camera_path.read_text(encoding="utf-8"))
            self.assertEqual(published["_calibration"]["camera_id"], "front")
            self.assertEqual(published["_calibration"]["evidence_scope"], "target_vehicle")
            self.assertEqual(len(published["_calibration"]["report_sha256"]), 64)
            self.assertEqual(
                published["_calibration"]["rectification_sha256"],
                payload["rectification_calibration_sha256"],
            )
            self.assertEqual(
                report["rectification"]["sha256"],
                payload["rectification_calibration_sha256"],
            )
            CameraModel.from_dict(published).validate()
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                run_calibration(source, report_path, camera_path)

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for real PnP calibration")
    def test_synthetic_scope_never_publishes_deployable_camera(self) -> None:
        intrinsics, truth = _cameras()
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            payload = _input_payload(
                directory, intrinsics, truth, evidence_scope="synthetic"
            )
            source = directory / "points.json"
            report_path = directory / "report.json"
            camera_path = directory / "camera.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            report = run_calibration(source, report_path, camera_path)
            self.assertTrue(report["qualified"])
            self.assertFalse(report["deployment_eligible"])
            self.assertFalse(camera_path.exists())


if __name__ == "__main__":
    unittest.main()
