from __future__ import annotations

import math
import json
import sys

import numpy as np
import pytest

from sanitation_vision.camera_calibration import (
    GroundControlPoint,
    calibrate_ground_extrinsics,
    parse_ground_point,
)
from sanitation_vision.geometry import CameraModel
from tools.calibrate_camera_ground import main as calibration_main


def cameras() -> tuple[CameraModel, CameraModel]:
    intrinsics = CameraModel(1280, 720, 820.0, 815.0, 640.0, 360.0, 1.0, 20.0, 20.0)
    base = CameraModel(1280, 720, 820.0, 815.0, 640.0, 360.0, 1.1, 24.0, 20.0)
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
        tuple(tuple(float(value) for value in row) for row in rotation),
        (0.25, 0.08, 1.10),
    )
    truth.validate()
    return intrinsics, truth


def points(camera: CameraModel, coordinates: list[tuple[float, float]], prefix: str) -> list[GroundControlPoint]:
    result = []
    for index, ground in enumerate(coordinates):
        pixel = camera.vehicle_ground_to_pixel(*ground)
        assert pixel is not None
        result.append(GroundControlPoint(f"{prefix}-{index}", pixel, ground))
    return result


CALIBRATION_XY = [
    (2.0, -0.8), (2.0, 0.8), (3.5, -1.2), (3.5, 1.2),
    (5.0, -1.5), (5.0, 0.0), (5.0, 1.5), (7.0, -1.0),
    (7.0, 1.0), (9.0, 0.0),
]
VALIDATION_XY = [(2.5, -0.3), (2.8, 0.5), (4.2, -0.6), (6.0, 0.7), (8.0, -0.4)]


def test_planar_pnp_recovers_full_camera_extrinsics() -> None:
    intrinsics, truth = cameras()
    report = calibrate_ground_extrinsics(
        intrinsics,
        points(truth, CALIBRATION_XY, "cal"),
        points(truth, VALIDATION_XY, "val"),
    )
    assert report["qualified"]
    assert report["validation"]["ground_error_m"]["p95"] < 1e-5
    origin = report["camera"]["translation_camera_to_vehicle_m"]
    assert origin == pytest.approx([0.25, 0.08, 1.10], abs=1e-5)
    assert report["camera"]["pitch_down_deg"] == pytest.approx(24.0, abs=1e-5)
    restored = CameraModel.from_dict(report["camera"])
    restored.validate()


def test_calibration_preserves_reviewed_fixed_self_occlusion_polygons() -> None:
    intrinsics, truth = cameras()
    intrinsics = CameraModel.from_dict({
        **intrinsics.to_dict(),
        "excluded_image_polygons": [
            [[0.0, 650.0], [1280.0, 650.0], [1280.0, 720.0], [0.0, 720.0]],
        ],
    })
    report = calibrate_ground_extrinsics(
        intrinsics,
        points(truth, CALIBRATION_XY, "cal"),
        points(truth, VALIDATION_XY, "val"),
    )
    assert report["qualified"]
    assert report["camera"]["excluded_image_polygons"] == [
        [[0.0, 650.0], [1280.0, 650.0], [1280.0, 720.0], [0.0, 720.0]],
    ]


def test_independent_bad_validation_points_fail_quality_gate() -> None:
    intrinsics, truth = cameras()
    validation = points(truth, VALIDATION_XY, "val")
    corrupted = [
        GroundControlPoint(point.point_id, (point.pixel_uv[0] + 40.0, point.pixel_uv[1]), point.vehicle_xy_m)
        for point in validation
    ]
    report = calibrate_ground_extrinsics(
        intrinsics,
        points(truth, CALIBRATION_XY, "cal"),
        corrupted,
    )
    assert not report["qualified"]
    assert not report["checks"]["validation_pixel_p95"]


def test_collinear_calibration_layout_is_rejected() -> None:
    intrinsics, truth = cameras()
    calibration = points(truth, [(float(x), 0.0) for x in range(2, 10)], "cal")
    with pytest.raises(ValueError, match="collinear"):
        calibrate_ground_extrinsics(
            intrinsics,
            calibration,
            points(truth, VALIDATION_XY, "val"),
        )


def test_ground_point_parser_rejects_non_forward_point() -> None:
    with pytest.raises(ValueError, match="forward"):
        parse_ground_point({
            "point_id": "behind", "pixel_uv": [10, 20], "vehicle_xy_m": [-1, 0],
        })


def test_duplicate_observation_across_fit_and_validation_is_rejected() -> None:
    intrinsics, truth = cameras()
    calibration = points(truth, CALIBRATION_XY, "cal")
    duplicate = GroundControlPoint(
        "val-duplicate", calibration[0].pixel_uv, calibration[0].vehicle_xy_m
    )
    validation = [duplicate, *points(truth, VALIDATION_XY, "val")]
    with pytest.raises(ValueError, match="duplicate control observations"):
        calibrate_ground_extrinsics(intrinsics, calibration, validation)


def test_control_pixel_outside_image_is_rejected() -> None:
    intrinsics, truth = cameras()
    calibration = points(truth, CALIBRATION_XY, "cal")
    calibration[0] = GroundControlPoint("cal-outside", (-1.0, 20.0), (2.0, 0.0))
    with pytest.raises(ValueError, match="outside the image"):
        calibrate_ground_extrinsics(
            intrinsics, calibration, points(truth, VALIDATION_XY, "val")
        )


def test_single_bad_fit_click_is_reported_and_robustly_excluded() -> None:
    intrinsics, truth = cameras()
    calibration = points(truth, CALIBRATION_XY, "cal")
    bad = calibration[4]
    calibration[4] = GroundControlPoint(
        bad.point_id, (bad.pixel_uv[0] + 80.0, bad.pixel_uv[1] - 50.0), bad.vehicle_xy_m
    )
    report = calibrate_ground_extrinsics(
        intrinsics,
        calibration,
        points(truth, VALIDATION_XY, "val"),
    )
    assert report["qualified"]
    assert report["robust_fit"]["outlier_point_ids"] == [bad.point_id]
    assert report["validation"]["ground_error_m"]["p95"] < 1e-5


def test_too_many_bad_fit_clicks_fail_inlier_gate() -> None:
    intrinsics, truth = cameras()
    calibration = points(truth, CALIBRATION_XY, "cal")
    for index in range(4):
        point = calibration[index]
        calibration[index] = GroundControlPoint(
            point.point_id,
            (point.pixel_uv[0] + 50.0 + index * 13.0, point.pixel_uv[1] - 45.0),
            point.vehicle_xy_m,
        )
    report = calibrate_ground_extrinsics(
        intrinsics,
        calibration,
        points(truth, VALIDATION_XY, "val"),
    )
    assert not report["qualified"]
    assert not report["checks"]["minimum_ransac_inliers"]
    assert not report["checks"]["minimum_ransac_inlier_fraction"]


def test_cli_publishes_hashed_immutable_camera_only_after_pass(tmp_path, monkeypatch) -> None:
    intrinsics, truth = cameras()
    payload = {
        "camera_intrinsics": intrinsics.to_dict(),
        "calibration_points": [
            {"point_id": point.point_id, "pixel_uv": point.pixel_uv, "vehicle_xy_m": point.vehicle_xy_m}
            for point in points(truth, CALIBRATION_XY, "cal")
        ],
        "validation_points": [
            {"point_id": point.point_id, "pixel_uv": point.pixel_uv, "vehicle_xy_m": point.vehicle_xy_m}
            for point in points(truth, VALIDATION_XY, "val")
        ],
    }
    source = tmp_path / "controls.json"
    report = tmp_path / "report.json"
    camera = tmp_path / "camera.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "calibrate_camera_ground.py", "--input", str(source),
        "--output", str(report), "--camera-output", str(camera),
    ])
    with pytest.raises(SystemExit) as completed:
        calibration_main()
    assert completed.value.code == 0
    published = json.loads(camera.read_text(encoding="utf-8"))
    assert published["_calibration"]["qualified"] is True
    assert len(published["_calibration"]["report_sha256"]) == 64
    CameraModel.from_dict(published).validate()
    with pytest.raises(FileExistsError, match="immutable"):
        calibration_main()


def test_cli_failure_writes_report_but_not_deployable_camera(tmp_path, monkeypatch) -> None:
    intrinsics, truth = cameras()
    validation = points(truth, VALIDATION_XY, "val")
    payload = {
        "camera_intrinsics": intrinsics.to_dict(),
        "calibration_points": [
            {"point_id": point.point_id, "pixel_uv": point.pixel_uv, "vehicle_xy_m": point.vehicle_xy_m}
            for point in points(truth, CALIBRATION_XY, "cal")
        ],
        "validation_points": [
            {
                "point_id": point.point_id,
                "pixel_uv": [point.pixel_uv[0] + 40.0, point.pixel_uv[1]],
                "vehicle_xy_m": point.vehicle_xy_m,
            }
            for point in validation
        ],
    }
    source = tmp_path / "bad-controls.json"
    report = tmp_path / "bad-report.json"
    camera = tmp_path / "camera-must-not-exist.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "calibrate_camera_ground.py", "--input", str(source),
        "--output", str(report), "--camera-output", str(camera),
    ])
    with pytest.raises(SystemExit) as completed:
        calibration_main()
    assert completed.value.code == 2
    assert json.loads(report.read_text(encoding="utf-8"))["qualified"] is False
    assert not camera.exists()
