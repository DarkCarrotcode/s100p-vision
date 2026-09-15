from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .camera_rectification import RECTIFICATION_PROTOCOL, RectificationCalibration
from .vendor_runtime.geometry import CameraModel


INPUT_SCHEMA = "cleaner.ground-control-calibration-input/1.1"
REPORT_SCHEMA = "sanitation-camera-ground-calibration/1"


@dataclass(frozen=True)
class GroundControlPoint:
    point_id: str
    pixel_uv: tuple[float, float]
    vehicle_xy_m: tuple[float, float]


def _exact_object(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} fields are incomplete or unknown")
    return value


def parse_ground_point(value: Any) -> GroundControlPoint:
    row = _exact_object(
        value, {"point_id", "pixel_uv", "vehicle_xy_m"}, "ground control point"
    )
    point_id = row["point_id"]
    if not isinstance(point_id, str) or not point_id.strip():
        raise ValueError("every ground control point requires a non-empty point_id")
    for key in ("pixel_uv", "vehicle_xy_m"):
        if not isinstance(row[key], list) or len(row[key]) != 2:
            raise ValueError(f"ground control point {point_id} requires two-value {key}")
    try:
        pixel = tuple(float(item) for item in row["pixel_uv"])
        ground = tuple(float(item) for item in row["vehicle_xy_m"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ground control point {point_id} has nonnumeric values") from exc
    if not all(math.isfinite(item) for item in pixel + ground):
        raise ValueError(f"ground control point {point_id} contains non-finite coordinates")
    if ground[0] <= 0.0:
        raise ValueError(f"ground control point {point_id} must lie forward of the vehicle")
    return GroundControlPoint(point_id.strip(), pixel, ground)


def _point_arrays(
    points: Sequence[GroundControlPoint],
) -> tuple[np.ndarray, np.ndarray]:
    object_points = np.asarray(
        [[point.vehicle_xy_m[0], point.vehicle_xy_m[1], 0.0] for point in points],
        dtype=np.float64,
    )
    image_points = np.asarray([point.pixel_uv for point in points], dtype=np.float64)
    return object_points, image_points


def _metrics(camera: CameraModel, points: Sequence[GroundControlPoint]) -> dict[str, Any]:
    pixel_errors: list[float] = []
    ground_errors: list[float] = []
    rows: list[dict[str, Any]] = []
    for point in points:
        predicted_pixel = camera.vehicle_ground_to_pixel(*point.vehicle_xy_m)
        predicted_ground = camera.pixel_to_vehicle_ground(*point.pixel_uv)
        if predicted_pixel is None or predicted_ground is None:
            raise ValueError(
                f"ground control point {point.point_id} cannot be projected by the fitted camera"
            )
        pixel_error = math.dist(predicted_pixel, point.pixel_uv)
        ground_error = math.dist(predicted_ground, point.vehicle_xy_m)
        pixel_errors.append(pixel_error)
        ground_errors.append(ground_error)
        rows.append({
            "point_id": point.point_id,
            "pixel_error_px": pixel_error,
            "ground_error_m": ground_error,
            "predicted_pixel_uv": (
                None if predicted_pixel is None else list(predicted_pixel)
            ),
            "predicted_vehicle_xy_m": (
                None if predicted_ground is None else list(predicted_ground)
            ),
        })
    pixel = np.asarray(pixel_errors, dtype=np.float64)
    ground = np.asarray(ground_errors, dtype=np.float64)
    return {
        "points": len(points),
        "pixel_error_px": {
            "rmse": float(np.sqrt(np.mean(pixel * pixel))),
            "p95": float(np.percentile(pixel, 95.0)),
            "maximum": float(np.max(pixel)),
        },
        "ground_error_m": {
            "rmse": float(np.sqrt(np.mean(ground * ground))),
            "p95": float(np.percentile(ground, 95.0)),
            "maximum": float(np.max(ground)),
        },
        "point_results": rows,
    }


def _coverage(
    points: Sequence[GroundControlPoint], width: int, height: int
) -> dict[str, Any]:
    ground = np.asarray([point.vehicle_xy_m for point in points], dtype=np.float64)
    pixels = np.asarray([point.pixel_uv for point in points], dtype=np.float64)
    return {
        "ground_rank": int(np.linalg.matrix_rank(ground - ground.mean(axis=0))),
        "forward_span_m": float(np.ptp(ground[:, 0])),
        "lateral_span_m": float(np.ptp(ground[:, 1])),
        "image_width_fraction": float(np.ptp(pixels[:, 0]) / width),
        "image_height_fraction": float(np.ptp(pixels[:, 1]) / height),
    }


def calibrate_ground_extrinsics(
    intrinsics: CameraModel,
    calibration_points: Sequence[GroundControlPoint],
    validation_points: Sequence[GroundControlPoint],
    *,
    minimum_calibration_points: int = 8,
    minimum_validation_points: int = 4,
    maximum_validation_pixel_p95: float = 3.0,
    maximum_validation_ground_rmse_m: float = 0.10,
    maximum_validation_ground_p95_m: float = 0.20,
    minimum_camera_height_m: float = 0.20,
    maximum_camera_height_m: float = 3.00,
    minimum_forward_span_m: float = 2.00,
    minimum_lateral_span_m: float = 1.00,
    minimum_image_width_fraction: float = 0.10,
    minimum_image_height_fraction: float = 0.10,
    ransac_reprojection_threshold_px: float = 3.0,
    minimum_inlier_fraction: float = 0.75,
) -> dict[str, Any]:
    """Solve full camera-to-base extrinsics with held-out physical points."""
    intrinsics.validate()
    if minimum_calibration_points < 4 or minimum_validation_points < 1:
        raise ValueError("ground calibration requires at least 4 fit and 1 validation points")
    if len(calibration_points) < minimum_calibration_points:
        raise ValueError(f"at least {minimum_calibration_points} calibration points are required")
    if len(validation_points) < minimum_validation_points:
        raise ValueError(f"at least {minimum_validation_points} independent validation points are required")
    identifiers = [point.point_id for point in (*calibration_points, *validation_points)]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("point ids must be unique across calibration and validation")
    for point in (*calibration_points, *validation_points):
        if not isinstance(point, GroundControlPoint):
            raise TypeError("ground calibration points must be GroundControlPoint values")
        if (
            not point.point_id.strip()
            or not all(math.isfinite(item) for item in point.pixel_uv + point.vehicle_xy_m)
            or point.vehicle_xy_m[0] <= 0.0
        ):
            raise ValueError("ground calibration point values are invalid")
        if not (
            0.0 <= point.pixel_uv[0] < intrinsics.width
            and 0.0 <= point.pixel_uv[1] < intrinsics.height
        ):
            raise ValueError(f"ground control point {point.point_id} lies outside the image")
    thresholds = (
        maximum_validation_pixel_p95,
        maximum_validation_ground_rmse_m,
        maximum_validation_ground_p95_m,
        minimum_camera_height_m,
        maximum_camera_height_m,
        minimum_forward_span_m,
        minimum_lateral_span_m,
        minimum_image_width_fraction,
        minimum_image_height_fraction,
        ransac_reprojection_threshold_px,
        minimum_inlier_fraction,
    )
    if any(not math.isfinite(item) or item <= 0.0 for item in thresholds):
        raise ValueError("ground calibration thresholds must be positive and finite")
    if minimum_camera_height_m >= maximum_camera_height_m:
        raise ValueError("minimum camera height must be below maximum camera height")
    if minimum_inlier_fraction > 1.0:
        raise ValueError("minimum inlier fraction must not exceed one")
    fit_pairs = {
        tuple(round(item, 12) for item in point.pixel_uv + point.vehicle_xy_m)
        for point in calibration_points
    }
    validation_pairs = {
        tuple(round(item, 12) for item in point.pixel_uv + point.vehicle_xy_m)
        for point in validation_points
    }
    if (
        fit_pairs & validation_pairs
        or len(fit_pairs) != len(calibration_points)
        or len(validation_pairs) != len(validation_points)
    ):
        raise ValueError("calibration and validation must contain unique observations")
    fit_coverage = _coverage(calibration_points, intrinsics.width, intrinsics.height)
    validation_coverage = _coverage(validation_points, intrinsics.width, intrinsics.height)
    if fit_coverage["ground_rank"] < 2:
        raise ValueError("calibration ground points must not be collinear")

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - board packaging failure path
        raise RuntimeError("OpenCV is required for ground-control calibration") from exc
    object_points, image_points = _point_arrays(calibration_points)
    camera_matrix = np.asarray([
        [intrinsics.fx, 0.0, intrinsics.cx],
        [0.0, intrinsics.fy, intrinsics.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    cv2.setRNGSeed(42)
    success, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        camera_matrix,
        np.zeros(5, dtype=np.float64),
        iterationsCount=1000,
        reprojectionError=ransac_reprojection_threshold_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or inliers is None or len(inliers) < 4:
        raise RuntimeError("OpenCV robust planar PnP failed")
    inlier_indices = np.asarray(inliers, dtype=int).reshape(-1)
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        object_points[inlier_indices],
        image_points[inlier_indices],
        camera_matrix,
        np.zeros(5, dtype=np.float64),
        rotation_vector,
        translation_vector,
    )
    vehicle_to_camera, _ = cv2.Rodrigues(rotation_vector)
    translation = np.asarray(translation_vector, dtype=np.float64).reshape(3)
    depths = (vehicle_to_camera @ object_points.T).T + translation
    camera_to_vehicle = vehicle_to_camera.T
    camera_origin = -(camera_to_vehicle @ translation)
    if camera_origin[2] <= 0.0 or np.any(depths[:, 2] <= 0.0):
        raise RuntimeError("robust planar PnP produced a physically invalid camera pose")
    optical_axis_vehicle = camera_to_vehicle[:, 2]
    pitch_down_deg = math.degrees(math.atan2(
        -float(optical_axis_vehicle[2]),
        math.hypot(float(optical_axis_vehicle[0]), float(optical_axis_vehicle[1])),
    ))
    calibrated = CameraModel(
        width=intrinsics.width,
        height=intrinsics.height,
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.cx,
        cy=intrinsics.cy,
        camera_height_m=float(camera_origin[2]),
        pitch_down_deg=pitch_down_deg,
        max_ground_range_m=intrinsics.max_ground_range_m,
        rotation_camera_to_vehicle=tuple(
            tuple(float(item) for item in row) for row in camera_to_vehicle
        ),
        translation_camera_to_vehicle_m=tuple(float(item) for item in camera_origin),
        excluded_image_polygons=intrinsics.excluded_image_polygons,
    )
    calibrated.validate()
    inlier_set = set(int(item) for item in inlier_indices)
    inlier_points = [
        point for index, point in enumerate(calibration_points) if index in inlier_set
    ]
    outlier_points = [
        point for index, point in enumerate(calibration_points) if index not in inlier_set
    ]
    inlier_coverage = _coverage(inlier_points, intrinsics.width, intrinsics.height)
    fit_metrics = _metrics(calibrated, calibration_points)
    inlier_metrics = _metrics(calibrated, inlier_points)
    validation_metrics = _metrics(calibrated, validation_points)
    raw_checks = {
        "calibration_point_count": len(calibration_points) >= minimum_calibration_points,
        "minimum_ransac_inliers": len(inlier_points) >= minimum_calibration_points,
        "minimum_ransac_inlier_fraction": (
            len(inlier_points) / len(calibration_points) >= minimum_inlier_fraction
        ),
        "validation_point_count": len(validation_points) >= minimum_validation_points,
        "calibration_ground_rank": fit_coverage["ground_rank"] == 2,
        "validation_ground_rank": validation_coverage["ground_rank"] == 2,
        "calibration_inlier_ground_rank": inlier_coverage["ground_rank"] == 2,
        "calibration_forward_span": (
            inlier_coverage["forward_span_m"] >= minimum_forward_span_m
        ),
        "calibration_lateral_span": (
            inlier_coverage["lateral_span_m"] >= minimum_lateral_span_m
        ),
        "calibration_image_width_span": (
            inlier_coverage["image_width_fraction"] >= minimum_image_width_fraction
        ),
        "calibration_image_height_span": (
            inlier_coverage["image_height_fraction"] >= minimum_image_height_fraction
        ),
        "camera_height_plausible": (
            minimum_camera_height_m <= camera_origin[2] <= maximum_camera_height_m
        ),
        "validation_pixel_p95": (
            validation_metrics["pixel_error_px"]["p95"]
            <= maximum_validation_pixel_p95
        ),
        "validation_ground_rmse": (
            validation_metrics["ground_error_m"]["rmse"]
            <= maximum_validation_ground_rmse_m
        ),
        "validation_ground_p95": (
            validation_metrics["ground_error_m"]["p95"]
            <= maximum_validation_ground_p95_m
        ),
    }
    # Comparisons involving NumPy arrays/scalars may yield numpy.bool_.  Reports
    # are a strict JSON protocol, so normalize every gate to a native bool rather
    # than weakening serialization with a custom NumPy encoder.
    checks = {name: bool(value) for name, value in raw_checks.items()}
    return {
        "schema": REPORT_SCHEMA,
        "camera": calibrated.to_dict(),
        "coverage": {
            "calibration": fit_coverage,
            "calibration_inliers": inlier_coverage,
            "validation": validation_coverage,
        },
        "calibration": fit_metrics,
        "robust_fit": {
            "reprojection_threshold_px": ransac_reprojection_threshold_px,
            "minimum_inlier_fraction": minimum_inlier_fraction,
            "inlier_count": len(inlier_points),
            "inlier_fraction": len(inlier_points) / len(calibration_points),
            "inlier_point_ids": [point.point_id for point in inlier_points],
            "outlier_point_ids": [point.point_id for point in outlier_points],
            "inlier_metrics": inlier_metrics,
        },
        "validation": validation_metrics,
        "checks": checks,
        "qualified": all(checks.values()),
        "scope": (
            "Undistorted-image planar ground-control extrinsics. Independent "
            "validation checks projection geometry; vibration, rolling shutter, "
            "vehicle pose and map accuracy require separate target-vehicle trials."
        ),
    }


def _lower_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        item not in "0123456789abcdef" for item in value
    ):
        raise ValueError(f"{label} requires a lowercase SHA-256")
    return value


def _load_rectified_intrinsics(
    input_path: Path, payload: dict[str, Any]
) -> tuple[CameraModel, RectificationCalibration, Path, str]:
    requested = payload["rectification_calibration"]
    if not isinstance(requested, str) or not requested.strip():
        raise ValueError("rectification_calibration path must be non-empty")
    rectification_path = Path(requested)
    if not rectification_path.is_absolute():
        rectification_path = input_path.parent / rectification_path
    rectification_path = rectification_path.resolve()
    raw = rectification_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = _lower_sha256(
        payload["rectification_calibration_sha256"],
        "rectification_calibration_sha256",
    )
    if actual_sha != expected_sha:
        raise ValueError("rectification calibration SHA-256 mismatch")
    rectification = RectificationCalibration.from_file(rectification_path)
    if rectification.camera_id != payload["camera_id"].strip():
        raise ValueError("rectification camera_id does not match ground-control input")
    matrix = rectification.rectified_camera_matrix
    width, height = rectification.rectified_size
    max_range = payload["max_ground_range_m"]
    if (
        isinstance(max_range, bool)
        or not isinstance(max_range, (int, float))
        or not math.isfinite(float(max_range))
        or float(max_range) <= 0.0
    ):
        raise ValueError("max_ground_range_m must be positive and finite")
    polygons = payload["excluded_image_polygons"]
    if not isinstance(polygons, list):
        raise ValueError("excluded_image_polygons must be an array")
    intrinsics = CameraModel.from_dict({
        "width": width,
        "height": height,
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
        # These two values only satisfy CameraModel's generic constructor.  The
        # solver estimates and replaces the complete pose before any projection.
        "camera_height_m": 1.0,
        "pitch_down_deg": 20.0,
        "max_ground_range_m": float(max_range),
        "excluded_image_polygons": polygons,
    })
    intrinsics.validate()
    return intrinsics, rectification, rectification_path, actual_sha


def _load_input(
    path: Path,
) -> tuple[
    dict[str, Any], CameraModel, RectificationCalibration, Path, str,
    list[GroundControlPoint], list[GroundControlPoint],
]:
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("ground-control input is not valid UTF-8 JSON") from exc
    payload = _exact_object(
        payload,
        {
            "schema", "camera_id", "evidence_scope",
            "rectification_calibration", "rectification_calibration_sha256",
            "max_ground_range_m", "excluded_image_polygons",
            "calibration_points", "validation_points",
        },
        "ground-control calibration input",
    )
    if payload["schema"] != INPUT_SCHEMA:
        raise ValueError("unsupported ground-control calibration input schema")
    if not isinstance(payload["camera_id"], str) or not payload["camera_id"].strip():
        raise ValueError("camera_id must be non-empty")
    if payload["evidence_scope"] not in {"target_vehicle", "synthetic"}:
        raise ValueError("evidence_scope must be target_vehicle or synthetic")
    if not isinstance(payload["calibration_points"], list) or not isinstance(
        payload["validation_points"], list
    ):
        raise ValueError("calibration_points and validation_points must be arrays")
    intrinsics, rectification, rectification_path, rectification_sha = (
        _load_rectified_intrinsics(path, payload)
    )
    return (
        payload,
        intrinsics,
        rectification,
        rectification_path,
        rectification_sha,
        [parse_ground_point(row) for row in payload["calibration_points"]],
        [parse_ground_point(row) for row in payload["validation_points"]],
    )


def run_calibration(
    input_path: str | Path,
    report_path: str | Path,
    camera_output_path: str | Path,
    **policy: Any,
) -> dict[str, Any]:
    source = Path(input_path).resolve()
    report_file = Path(report_path).resolve()
    camera_file = Path(camera_output_path).resolve()
    if report_file == camera_file:
        raise ValueError("report and camera output paths must differ")
    if report_file.exists() or camera_file.exists():
        raise FileExistsError("calibration outputs are immutable; choose new versioned paths")
    (
        payload, intrinsics, rectification, rectification_path,
        rectification_sha, fit, validation,
    ) = _load_input(source)
    source_bytes = source.read_bytes()
    report = calibrate_ground_extrinsics(intrinsics, fit, validation, **policy)
    report.update({
        "input": str(source),
        "input_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "camera_id": payload["camera_id"].strip(),
        "evidence_scope": payload["evidence_scope"],
        "rectification": {
            "path": str(rectification_path),
            "sha256": rectification_sha,
            "protocol": RECTIFICATION_PROTOCOL,
            "camera_id": rectification.camera_id,
            "lens_model": rectification.lens_model,
            "rectified_image_size": list(rectification.rectified_size),
            "rectified_camera_matrix": rectification.rectified_camera_matrix.tolist(),
        },
        "deployment_eligible": (
            report["qualified"] and payload["evidence_scope"] == "target_vehicle"
        ),
        "map_write_allowed": False,
        "motion_authorized": False,
    })
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = json.dumps(
        report, ensure_ascii=False, indent=2, allow_nan=False
    ).encode("utf-8")
    with report_file.open("xb") as stream:
        stream.write(report_bytes)
    if report["deployment_eligible"]:
        camera_file.parent.mkdir(parents=True, exist_ok=True)
        published = dict(report["camera"])
        published["_calibration"] = {
            "schema": report["schema"],
            "qualified": True,
            "evidence_scope": "target_vehicle",
            "camera_id": report["camera_id"],
            "input_sha256": report["input_sha256"],
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "report": str(report_file),
            "rectification_sha256": rectification_sha,
        }
        with camera_file.open("x", encoding="utf-8") as stream:
            json.dump(published, stream, ensure_ascii=False, indent=2)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cleaner-vision-calibrate-ground-extrinsics",
        description=(
            "Solve camera-to-base_link extrinsics from undistorted target-vehicle "
            "ground control points and an independent validation split"
        ),
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--camera-output", required=True)
    parser.add_argument("--minimum-calibration-points", type=int, default=8)
    parser.add_argument("--minimum-validation-points", type=int, default=4)
    parser.add_argument("--maximum-validation-pixel-p95", type=float, default=3.0)
    parser.add_argument("--maximum-validation-ground-rmse-m", type=float, default=0.10)
    parser.add_argument("--maximum-validation-ground-p95-m", type=float, default=0.20)
    parser.add_argument("--ransac-reprojection-threshold-px", type=float, default=3.0)
    parser.add_argument("--minimum-inlier-fraction", type=float, default=0.75)
    args = parser.parse_args(argv)
    report = run_calibration(
        args.input,
        args.report,
        args.camera_output,
        minimum_calibration_points=args.minimum_calibration_points,
        minimum_validation_points=args.minimum_validation_points,
        maximum_validation_pixel_p95=args.maximum_validation_pixel_p95,
        maximum_validation_ground_rmse_m=args.maximum_validation_ground_rmse_m,
        maximum_validation_ground_p95_m=args.maximum_validation_ground_p95_m,
        ransac_reprojection_threshold_px=args.ransac_reprojection_threshold_px,
        minimum_inlier_fraction=args.minimum_inlier_fraction,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["deployment_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
