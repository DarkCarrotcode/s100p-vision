from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cleaner_vision.camera_rectification import RectificationCalibration
from cleaner_vision.intrinsic_calibration import (
    CalibrationView,
    _board_points,
    calibrate_intrinsics,
    run_from_directories,
)


HAS_CV2 = importlib.util.find_spec("cv2") is not None


def _synthetic_views():
    import cv2

    size = (1280, 720)
    board = _board_points(9, 6, 0.04)
    camera = np.asarray([
        [815.0, 0.0, 640.0],
        [0.0, 810.0, 360.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    distortion = np.asarray([-0.08, 0.018, 0.001, -0.0005, -0.003])
    poses = []
    for z in (0.62, 0.75, 0.92, 1.10):
        for x in (-0.42, -0.22, 0.0, 0.18):
            for y in (-0.22, -0.05, 0.12):
                rvec = np.asarray([
                    0.10 * (x + 0.1), -0.12 * y, 0.08 * (x - y)
                ], dtype=np.float64)
                tvec = np.asarray([x, y, z], dtype=np.float64)
                projected, _ = cv2.projectPoints(
                    board, rvec, tvec, camera, distortion
                )
                points = projected.reshape(-1, 2)
                if (
                    np.min(points[:, 0]) >= 8.0
                    and np.max(points[:, 0]) < size[0] - 8.0
                    and np.min(points[:, 1]) >= 8.0
                    and np.max(points[:, 1]) < size[1] - 8.0
                ):
                    poses.append(points)
    if len(poses) < 20:
        raise AssertionError("synthetic checkerboard pose generator has too few views")
    fit = [CalibrationView(f"fit-{index:02d}", points) for index, points in enumerate(poses[:15])]
    validation = [
        CalibrationView(f"val-{index:02d}", points)
        for index, points in enumerate(poses[15:20])
    ]
    return fit, validation, size


def _synthetic_fisheye_views():
    import cv2

    size = (1280, 720)
    board = _board_points(9, 6, 0.04).reshape(-1, 1, 3)
    camera = np.asarray([
        [540.0, 0.0, 640.0],
        [0.0, 535.0, 360.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    distortion = np.asarray([-0.035, 0.006, -0.001, 0.0002], dtype=np.float64)
    poses = []
    for z in (0.48, 0.60, 0.75, 0.92, 1.10):
        for x in (-0.58, -0.34, -0.10, 0.15, 0.38):
            for y in (-0.26, -0.08, 0.12):
                rvec = np.asarray([
                    0.18 * (y + 0.05), -0.16 * (x + 0.05), 0.10 * (x - y)
                ], dtype=np.float64)
                tvec = np.asarray([x, y, z], dtype=np.float64)
                projected, _ = cv2.fisheye.projectPoints(
                    board, rvec, tvec, camera, distortion
                )
                points = projected.reshape(-1, 2)
                if (
                    np.min(points[:, 0]) >= 8.0
                    and np.max(points[:, 0]) < size[0] - 8.0
                    and np.min(points[:, 1]) >= 8.0
                    and np.max(points[:, 1]) < size[1] - 8.0
                ):
                    poses.append(points)
    if len(poses) < 20:
        raise AssertionError("synthetic fisheye pose generator has too few views")
    fit = [
        CalibrationView(f"fisheye-fit-{index:02d}", points)
        for index, points in enumerate(poses[:15])
    ]
    validation = [
        CalibrationView(f"fisheye-val-{index:02d}", points)
        for index, points in enumerate(poses[15:20])
    ]
    return fit, validation, size


class IntrinsicCalibrationTests(unittest.TestCase):
    def test_board_contract_rejects_invalid_geometry(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid"):
            _board_points(2, 6, 0.04)
        with self.assertRaisesRegex(ValueError, "invalid"):
            _board_points(9, 6, 0.0)

    def test_empty_directories_fail_before_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            fit = directory / "fit"
            validation = directory / "validation"
            fit.mkdir()
            validation.mkdir()
            output = directory / "report.json"
            with self.assertRaisesRegex(ValueError, "no supported images"):
                run_from_directories(
                    fit, validation, output,
                    camera_id="front", lens_model="brown_conrady",
                    board_columns=9, board_rows=6, square_size_m=0.04,
                    evidence_scope="target_vehicle", reviewer="operator",
                )
            self.assertFalse(output.exists())

    def test_existing_rectification_sibling_fails_before_reading_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            output = directory / "intrinsic_report_v1.json"
            sibling = directory / "intrinsic_report_v1.rectification.json"
            sibling.write_text("do-not-overwrite", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                run_from_directories(
                    directory / "missing-fit",
                    directory / "missing-validation",
                    output,
                    camera_id="front", lens_model="brown_conrady",
                    board_columns=9, board_rows=6, square_size_m=0.04,
                    evidence_scope="target_vehicle", reviewer="operator",
                )
            self.assertFalse(output.exists())
            self.assertEqual(sibling.read_text(encoding="utf-8"), "do-not-overwrite")

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for checkerboard image decoding")
    def test_renamed_identical_image_cannot_cross_fit_validation_split(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            fit = directory / "fit"
            validation = directory / "validation"
            fit.mkdir()
            validation.mkdir()
            frame = np.full((120, 160), 127, dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", frame)
            self.assertTrue(ok)
            raw = encoded.tobytes()
            (fit / "fit-name.png").write_bytes(raw)
            (validation / "renamed-validation.png").write_bytes(raw)
            output = directory / "report.json"
            with self.assertRaisesRegex(ValueError, "SHA-256 values overlap"):
                run_from_directories(
                    fit, validation, output,
                    camera_id="front", lens_model="brown_conrady",
                    board_columns=9, board_rows=6, square_size_m=0.04,
                    evidence_scope="target_vehicle", reviewer="operator",
                )
            self.assertFalse(output.exists())

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for numeric intrinsic calibration")
    def test_brown_calibration_uses_disjoint_validation_and_runtime_schema(self) -> None:
        fit, validation, size = _synthetic_views()
        result = calibrate_intrinsics(
            fit,
            validation,
            camera_id="front",
            lens_model="brown_conrady",
            image_size=size,
            board_columns=9,
            board_rows=6,
            square_size_m=0.04,
            calibration_source="synthetic-observations",
            dataset_sha256="a" * 64,
            evidence_scope="target_vehicle",
            reviewer="unit-test",
            minimum_axis_coverage=0.55,
        )
        self.assertTrue(result["deployment_eligible"])
        self.assertTrue(all(type(value) is bool for value in result["checks"].values()))
        self.assertLess(result["calibration"]["calibration"]["validation_p95_px"], 0.05)
        with tempfile.TemporaryDirectory() as directory_name:
            path = Path(directory_name) / "rectification.json"
            path.write_text(json.dumps(result["calibration"]), encoding="utf-8")
            loaded = RectificationCalibration.from_file(
                path, minimum_axis_coverage=0.55
            )
            self.assertEqual(loaded.camera_id, "front")

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for numeric intrinsic calibration")
    def test_synthetic_or_unreviewed_calibration_never_qualifies(self) -> None:
        fit, validation, size = _synthetic_views()
        common = dict(
            camera_id="front_left",
            lens_model="brown_conrady",
            image_size=size,
            board_columns=9,
            board_rows=6,
            square_size_m=0.04,
            calibration_source="synthetic-observations",
            dataset_sha256="b" * 64,
            minimum_axis_coverage=0.55,
        )
        synthetic = calibrate_intrinsics(
            fit, validation, evidence_scope="synthetic", reviewer="unit-test", **common
        )
        self.assertFalse(synthetic["deployment_eligible"])
        self.assertFalse(synthetic["checks"]["evidence_scope_target_vehicle"])
        unreviewed = calibrate_intrinsics(
            fit, validation, evidence_scope="target_vehicle", reviewer="", **common
        )
        self.assertFalse(unreviewed["deployment_eligible"])
        self.assertFalse(unreviewed["checks"]["reviewer_present"])

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for numeric intrinsic calibration")
    def test_fisheye_calibration_matches_runtime_rectification_schema(self) -> None:
        fit, validation, size = _synthetic_fisheye_views()
        result = calibrate_intrinsics(
            fit,
            validation,
            camera_id="front_left",
            lens_model="opencv_fisheye",
            image_size=size,
            board_columns=9,
            board_rows=6,
            square_size_m=0.04,
            calibration_source="synthetic-fisheye-observations",
            dataset_sha256="d" * 64,
            evidence_scope="target_vehicle",
            reviewer="unit-test",
            minimum_axis_coverage=0.45,
        )
        self.assertTrue(result["deployment_eligible"])
        self.assertEqual(
            len(result["calibration"]["distortion_coefficients"]), 4
        )
        self.assertLess(
            result["calibration"]["calibration"]["validation_p95_px"], 0.10
        )
        with tempfile.TemporaryDirectory() as directory_name:
            path = Path(directory_name) / "fisheye.json"
            path.write_text(json.dumps(result["calibration"]), encoding="utf-8")
            loaded = RectificationCalibration.from_file(
                path, minimum_axis_coverage=0.45
            )
            self.assertEqual(loaded.lens_model, "opencv_fisheye")

    @unittest.skipUnless(HAS_CV2, "OpenCV is required for numeric intrinsic calibration")
    def test_overlapping_view_identity_is_rejected(self) -> None:
        fit, validation, size = _synthetic_views()
        validation[0] = CalibrationView(fit[0].view_id, validation[0].image_points)
        with self.assertRaisesRegex(ValueError, "overlap"):
            calibrate_intrinsics(
                fit,
                validation,
                camera_id="front",
                lens_model="brown_conrady",
                image_size=size,
                board_columns=9,
                board_rows=6,
                square_size_m=0.04,
                calibration_source="test",
                dataset_sha256="c" * 64,
                evidence_scope="target_vehicle",
                reviewer="unit-test",
                minimum_axis_coverage=0.55,
            )


if __name__ == "__main__":
    unittest.main()
