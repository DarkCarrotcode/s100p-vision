from __future__ import annotations

import math

import numpy as np
import pytest

from sanitation_vision.ground_plane_estimation import (
    GroundPlaneEstimationError,
    GroundPlaneEstimatorConfig,
    estimate_ground_plane,
)


def synthetic_cloud(*, seed: int = 7) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    angle = math.radians(8.0)
    normal = np.asarray([math.sin(angle), 0.0, math.cos(angle)])
    offset = 0.04
    x = rng.uniform(0.5, 9.0, 1000)
    y = rng.uniform(-2.5, 2.5, 1000)
    z = -(normal[0] * x + normal[1] * y + offset) / normal[2]
    road = np.column_stack((x, y, z))
    road += rng.normal(0.0, 0.008, road.shape) * normal
    obstacles = np.column_stack((
        rng.uniform(0.5, 9.0, 220),
        rng.uniform(-2.5, 2.5, 220),
        rng.uniform(-0.2, 1.5, 220),
    ))
    return np.vstack((road, obstacles)), normal, offset


def test_ransac_pca_recovers_tilted_road_with_obstacle_outliers() -> None:
    points, normal, offset = synthetic_cloud()
    estimate = estimate_ground_plane(points)
    assert estimate.qualified
    assert estimate.plane is not None
    angle_error = math.degrees(math.acos(float(np.clip(np.dot(estimate.plane.normal, normal), -1, 1))))
    assert angle_error < 0.1
    assert estimate.plane.offset_m == pytest.approx(offset, abs=0.01)
    assert estimate.inlier_ratio > 0.80
    assert estimate.residual_rmse_m < 0.02
    assert estimate.to_dict()["schema"] == "sanitation-ground-plane-estimate/1"


def test_sparse_or_narrow_support_is_reported_but_not_released() -> None:
    points, _, _ = synthetic_cloud()
    narrow = points[:70].copy()
    narrow[:, 1] = np.linspace(-0.1, 0.1, len(narrow))
    estimate = estimate_ground_plane(narrow)
    assert not estimate.qualified
    assert estimate.plane is None
    assert not estimate.checks["minimum_roi_points"]
    assert not estimate.checks["lateral_coverage"]


def test_points_outside_roi_do_not_create_a_plane() -> None:
    points = np.asarray([[20.0, 0.0, 0.0], [21.0, 1.0, 0.0], [22.0, -1.0, 0.0]])
    with pytest.raises(GroundPlaneEstimationError, match="road ROI"):
        estimate_ground_plane(points)


def test_estimator_rejects_raw_imu_source_label() -> None:
    with pytest.raises(ValueError, match="relative-road sensor"):
        GroundPlaneEstimatorConfig(source="raw_imu").validate()


def test_estimator_is_deterministic_for_a_fixed_seed() -> None:
    points, _, _ = synthetic_cloud()
    left = estimate_ground_plane(points).to_dict()
    right = estimate_ground_plane(points).to_dict()
    assert left == right
