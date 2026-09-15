from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .geometry import CameraModel


@dataclass(frozen=True)
class GroundControlPoint:
    point_id: str
    pixel_uv: tuple[float, float]
    vehicle_xy_m: tuple[float, float]


def parse_ground_point(row: dict[str, Any]) -> GroundControlPoint:
    point_id = str(row.get("point_id", ""))
    pixel = tuple(float(value) for value in row["pixel_uv"])
    ground = tuple(float(value) for value in row["vehicle_xy_m"])
    if not point_id:
        raise ValueError("every ground control point requires point_id")
    if len(pixel) != 2 or len(ground) != 2:
        raise ValueError(f"ground control point {point_id} requires two pixel and ground coordinates")
    if not all(math.isfinite(value) for value in pixel + ground):
        raise ValueError(f"ground control point {point_id} contains non-finite coordinates")
    if ground[0] <= 0.0:
        raise ValueError(f"ground control point {point_id} must lie forward of the vehicle origin")
    return GroundControlPoint(point_id, pixel, ground)


def _arrays(points: list[GroundControlPoint]) -> tuple[np.ndarray, np.ndarray]:
    object_points = np.asarray(
        [[point.vehicle_xy_m[0], point.vehicle_xy_m[1], 0.0] for point in points],
        dtype=np.float64,
    )
    image_points = np.asarray([point.pixel_uv for point in points], dtype=np.float64)
    return object_points, image_points


def _percentile(values: np.ndarray, fraction: float) -> float:
    return float(np.percentile(values, fraction * 100.0))


def evaluate_ground_calibration(
    camera: CameraModel,
    points: list[GroundControlPoint],
) -> dict[str, Any]:
    pixel_errors: list[float] = []
    ground_errors: list[float] = []
    rows: list[dict[str, Any]] = []
    for point in points:
        predicted_pixel = camera.vehicle_ground_to_pixel(*point.vehicle_xy_m)
        predicted_ground = camera.pixel_to_vehicle_ground(*point.pixel_uv)
        if predicted_pixel is None or predicted_ground is None:
            pixel_error = ground_error = math.inf
        else:
            pixel_error = math.dist(predicted_pixel, point.pixel_uv)
            ground_error = math.dist(predicted_ground, point.vehicle_xy_m)
        pixel_errors.append(pixel_error)
        ground_errors.append(ground_error)
        rows.append({
            "point_id": point.point_id,
            "pixel_error_px": pixel_error,
            "ground_error_m": ground_error,
            "predicted_pixel_uv": None if predicted_pixel is None else list(predicted_pixel),
            "predicted_vehicle_xy_m": None if predicted_ground is None else list(predicted_ground),
        })
    pixel = np.asarray(pixel_errors, dtype=np.float64)
    ground = np.asarray(ground_errors, dtype=np.float64)
    return {
        "points": len(points),
        "pixel_error_px": {
            "rmse": float(np.sqrt(np.mean(pixel * pixel))),
            "p95": _percentile(pixel, 0.95),
            "maximum": float(np.max(pixel)),
        },
        "ground_error_m": {
            "rmse": float(np.sqrt(np.mean(ground * ground))),
            "p95": _percentile(ground, 0.95),
            "maximum": float(np.max(ground)),
        },
        "point_results": rows,
    }


def _coverage(points: list[GroundControlPoint], width: int, height: int) -> dict[str, Any]:
    ground = np.asarray([point.vehicle_xy_m for point in points], dtype=np.float64)
    pixels = np.asarray([point.pixel_uv for point in points], dtype=np.float64)
    centered_rank = int(np.linalg.matrix_rank(ground - ground.mean(axis=0)))
    return {
        "ground_rank": centered_rank,
        "forward_span_m": float(np.ptp(ground[:, 0])),
        "lateral_span_m": float(np.ptp(ground[:, 1])),
        "image_width_fraction": float(np.ptp(pixels[:, 0]) / width),
        "image_height_fraction": float(np.ptp(pixels[:, 1]) / height),
    }


def calibrate_ground_extrinsics(
    intrinsics: CameraModel,
    calibration_points: list[GroundControlPoint],
    validation_points: list[GroundControlPoint],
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
    intrinsics.validate()
    if minimum_calibration_points < 4 or minimum_validation_points < 1:
        raise ValueError("camera calibration requires at least 4 fit and 1 validation points")
    if len(calibration_points) < minimum_calibration_points:
        raise ValueError(f"at least {minimum_calibration_points} calibration points are required")
    if len(validation_points) < minimum_validation_points:
        raise ValueError(f"at least {minimum_validation_points} independent validation points are required")
    identifiers = [point.point_id for point in calibration_points + validation_points]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("ground control point ids must be unique across calibration and validation")
    for point in calibration_points + validation_points:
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
    if any(not math.isfinite(value) or value <= 0.0 for value in thresholds):
        raise ValueError("camera calibration quality thresholds must be positive and finite")
    if minimum_camera_height_m >= maximum_camera_height_m:
        raise ValueError("minimum camera height must be below maximum camera height")
    if minimum_inlier_fraction > 1.0:
        raise ValueError("minimum inlier fraction must not exceed 1")
    calibration_pairs = {
        tuple(round(value, 12) for value in point.pixel_uv + point.vehicle_xy_m)
        for point in calibration_points
    }
    validation_pairs = {
        tuple(round(value, 12) for value in point.pixel_uv + point.vehicle_xy_m)
        for point in validation_points
    }
    if calibration_pairs & validation_pairs:
        raise ValueError("calibration and validation contain duplicate control observations")
    if len(calibration_pairs) != len(calibration_points) or len(validation_pairs) != len(validation_points):
        raise ValueError("duplicate control observations exist within a split")
    calibration_coverage = _coverage(calibration_points, intrinsics.width, intrinsics.height)
    validation_coverage = _coverage(validation_points, intrinsics.width, intrinsics.height)
    if calibration_coverage["ground_rank"] < 2:
        raise ValueError("calibration ground points must not be collinear")

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for ground-control-point calibration") from error
    object_points, image_points = _arrays(calibration_points)
    camera_matrix = np.asarray([
        [intrinsics.fx, 0.0, intrinsics.cx],
        [0.0, intrinsics.fy, intrinsics.cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    cv2.setRNGSeed(42)
    success, rotation_vector, translation_vector, inlier_indices = cv2.solvePnPRansac(
        object_points,
        image_points,
        camera_matrix,
        np.zeros(5, dtype=np.float64),
        iterationsCount=1000,
        reprojectionError=ransac_reprojection_threshold_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or inlier_indices is None or len(inlier_indices) < 4:
        raise RuntimeError("OpenCV robust planar PnP failed")
    inlier_array = np.asarray(inlier_indices, dtype=int).reshape(-1)
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        object_points[inlier_array],
        image_points[inlier_array],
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
            tuple(float(value) for value in row) for row in camera_to_vehicle
        ),
        translation_camera_to_vehicle_m=tuple(float(value) for value in camera_origin),
        excluded_image_polygons=intrinsics.excluded_image_polygons,
    )
    calibrated.validate()
    inlier_set = set(int(value) for value in inlier_array)
    inlier_points = [point for index, point in enumerate(calibration_points) if index in inlier_set]
    outlier_points = [point for index, point in enumerate(calibration_points) if index not in inlier_set]
    inlier_coverage = _coverage(inlier_points, intrinsics.width, intrinsics.height)
    calibration_metrics = evaluate_ground_calibration(calibrated, calibration_points)
    inlier_metrics = evaluate_ground_calibration(calibrated, inlier_points)
    validation_metrics = evaluate_ground_calibration(calibrated, validation_points)
    origin = calibrated.translation_camera_to_vehicle_m
    checks = {
        "calibration_point_count": len(calibration_points) >= minimum_calibration_points,
        "minimum_ransac_inliers": len(inlier_points) >= minimum_calibration_points,
        "minimum_ransac_inlier_fraction": len(inlier_points) / len(calibration_points) >= minimum_inlier_fraction,
        "validation_point_count": len(validation_points) >= minimum_validation_points,
        "calibration_ground_rank": calibration_coverage["ground_rank"] == 2,
        "validation_ground_rank": validation_coverage["ground_rank"] == 2,
        "calibration_inlier_ground_rank": inlier_coverage["ground_rank"] == 2,
        "calibration_forward_span": inlier_coverage["forward_span_m"] >= minimum_forward_span_m,
        "calibration_lateral_span": inlier_coverage["lateral_span_m"] >= minimum_lateral_span_m,
        "calibration_image_width_span": inlier_coverage["image_width_fraction"] >= minimum_image_width_fraction,
        "calibration_image_height_span": inlier_coverage["image_height_fraction"] >= minimum_image_height_fraction,
        "camera_height_plausible": minimum_camera_height_m <= origin[2] <= maximum_camera_height_m,
        "validation_pixel_p95": validation_metrics["pixel_error_px"]["p95"] <= maximum_validation_pixel_p95,
        "validation_ground_rmse": validation_metrics["ground_error_m"]["rmse"] <= maximum_validation_ground_rmse_m,
        "validation_ground_p95": validation_metrics["ground_error_m"]["p95"] <= maximum_validation_ground_p95_m,
    }
    return {
        "schema": "sanitation-camera-ground-calibration/1",
        "camera": calibrated.to_dict(),
        "coverage": {
            "calibration": calibration_coverage,
            "calibration_inliers": inlier_coverage,
            "validation": validation_coverage,
        },
        "calibration": calibration_metrics,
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
            "Undistorted-image planar ground-control-point extrinsics. Independent validation "
            "checks projection geometry only; vibration, rolling shutter, localization and map "
            "accuracy require target-vehicle trials."
        ),
    }
