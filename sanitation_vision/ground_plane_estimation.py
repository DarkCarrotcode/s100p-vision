from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .geometry import GroundPlane


class GroundPlaneEstimationError(RuntimeError):
    """Raised when no non-degenerate local road-plane candidate can be fitted."""


@dataclass(frozen=True)
class GroundPlaneEstimatorConfig:
    minimum_forward_m: float = 0.30
    maximum_forward_m: float = 10.0
    maximum_abs_lateral_m: float = 3.0
    maximum_abs_vertical_m: float = 5.0
    minimum_points: int = 80
    minimum_inliers: int = 60
    ransac_iterations: int = 128
    inlier_distance_m: float = 0.05
    minimum_inlier_ratio: float = 0.65
    maximum_rmse_m: float = 0.035
    maximum_p95_residual_m: float = 0.06
    minimum_forward_span_m: float = 2.0
    minimum_lateral_span_m: float = 1.0
    maximum_tilt_deg: float = 20.0
    maximum_abs_offset_m: float = 0.30
    minimum_confidence: float = 0.80
    random_seed: int = 0
    source: str = "lidar_ransac_pca"

    def validate(self) -> None:
        finite_positive = (
            self.minimum_forward_m,
            self.maximum_forward_m,
            self.maximum_abs_lateral_m,
            self.maximum_abs_vertical_m,
            self.inlier_distance_m,
            self.maximum_rmse_m,
            self.maximum_p95_residual_m,
            self.minimum_forward_span_m,
            self.minimum_lateral_span_m,
            self.maximum_tilt_deg,
            self.maximum_abs_offset_m,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in finite_positive):
            raise ValueError("ground-plane estimator limits must be positive and finite")
        if self.maximum_forward_m <= self.minimum_forward_m:
            raise ValueError("maximum forward range must exceed the minimum")
        if self.minimum_points < 3 or self.minimum_inliers < 3:
            raise ValueError("ground-plane estimation requires at least three points/inliers")
        if self.minimum_inliers > self.minimum_points:
            raise ValueError("minimum inliers cannot exceed minimum input points")
        if self.ransac_iterations < 1:
            raise ValueError("RANSAC iterations must be positive")
        for name, value in (
            ("minimum_inlier_ratio", self.minimum_inlier_ratio),
            ("minimum_confidence", self.minimum_confidence),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.maximum_p95_residual_m < self.maximum_rmse_m:
            raise ValueError("P95 residual limit cannot be smaller than the RMSE limit")
        if not self.source or self.source in {"imu", "raw_imu", "absolute_imu_attitude"}:
            raise ValueError("ground-plane estimator source must identify a relative-road sensor")


@dataclass(frozen=True)
class GroundPlaneEstimate:
    candidate_plane: GroundPlane
    plane: GroundPlane | None
    input_points: int
    roi_points: int
    inliers: int
    inlier_ratio: float
    residual_rmse_m: float
    residual_p95_m: float
    forward_span_m: float
    lateral_span_m: float
    checks: dict[str, bool]

    @property
    def qualified(self) -> bool:
        return self.plane is not None and all(self.checks.values())

    def to_dict(self) -> dict:
        return {
            "schema": "sanitation-ground-plane-estimate/1",
            "qualified": self.qualified,
            "plane": None if self.plane is None else self.plane.to_dict(),
            "candidate_plane": self.candidate_plane.to_dict(),
            "metrics": {
                "input_points": self.input_points,
                "roi_points": self.roi_points,
                "inliers": self.inliers,
                "inlier_ratio": self.inlier_ratio,
                "residual_rmse_m": self.residual_rmse_m,
                "residual_p95_m": self.residual_p95_m,
                "forward_span_m": self.forward_span_m,
                "lateral_span_m": self.lateral_span_m,
            },
            "checks": dict(self.checks),
        }


def _fit_pca(points: np.ndarray) -> tuple[np.ndarray, float]:
    centre = np.mean(points, axis=0)
    covariance = (points - centre).T @ (points - centre) / len(points)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, int(np.argmin(eigenvalues))]
    if normal[2] < 0.0:
        normal = -normal
    normal = normal / np.linalg.norm(normal)
    return normal, -float(np.dot(normal, centre))


def _candidate_confidence(inlier_ratio: float, rmse_m: float, rmse_limit_m: float) -> float:
    # Support reflects how dominant the plane is; the quality term becomes 0.8
    # at the hard RMSE limit and decreases exponentially for rougher planes.
    support = 0.5 + 0.5 * float(np.clip(inlier_ratio, 0.0, 1.0))
    quality = math.exp(-0.22314355131420976 * rmse_m / rmse_limit_m)
    return float(np.clip(support * quality, 0.0, 1.0))


def estimate_ground_plane(
    points_vehicle_xyz: Iterable[Iterable[float]] | np.ndarray,
    config: GroundPlaneEstimatorConfig | None = None,
) -> GroundPlaneEstimate:
    """Fit a dominant local road plane from vehicle-frame 3-D points.

    RANSAC rejects obstacle points, then two PCA/refit passes reduce sampling
    noise. A candidate is returned for diagnostics, but ``plane`` is populated
    only when every geometry and quality gate passes.
    """

    cfg = config or GroundPlaneEstimatorConfig()
    cfg.validate()
    raw = np.asarray(points_vehicle_xyz, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("ground-plane points must have shape (N, 3)")
    input_count = len(raw)
    finite = np.all(np.isfinite(raw), axis=1)
    roi_mask = (
        finite
        & (raw[:, 0] >= cfg.minimum_forward_m)
        & (raw[:, 0] <= cfg.maximum_forward_m)
        & (np.abs(raw[:, 1]) <= cfg.maximum_abs_lateral_m)
        & (np.abs(raw[:, 2]) <= cfg.maximum_abs_vertical_m)
    )
    points = raw[roi_mask]
    if len(points) < 3:
        raise GroundPlaneEstimationError("fewer than three finite points remain in the road ROI")

    rng = np.random.default_rng(cfg.random_seed)
    best_mask: np.ndarray | None = None
    best_score: tuple[int, float] | None = None
    for _ in range(cfg.ransac_iterations):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = float(np.linalg.norm(normal))
        if length <= 1e-8:
            continue
        normal /= length
        if normal[2] < 0.0:
            normal = -normal
        tilt = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))
        if tilt > cfg.maximum_tilt_deg:
            continue
        offset = -float(np.dot(normal, sample[0]))
        residuals = np.abs(points @ normal + offset)
        inliers = residuals <= cfg.inlier_distance_m
        count = int(np.count_nonzero(inliers))
        if count < 3:
            continue
        score = (count, -float(np.mean(residuals[inliers])))
        if best_score is None or score > best_score:
            best_score = score
            best_mask = inliers
    if best_mask is None:
        raise GroundPlaneEstimationError("RANSAC found no non-degenerate road-plane candidate")

    normal = np.asarray([0.0, 0.0, 1.0])
    offset = 0.0
    inlier_mask = best_mask
    for _ in range(2):
        normal, offset = _fit_pca(points[inlier_mask])
        residuals_all = np.abs(points @ normal + offset)
        next_mask = residuals_all <= cfg.inlier_distance_m
        if np.count_nonzero(next_mask) < 3:
            break
        inlier_mask = next_mask

    residuals = np.abs(points[inlier_mask] @ normal + offset)
    inlier_count = int(len(residuals))
    ratio = inlier_count / len(points)
    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    p95 = float(np.percentile(residuals, 95))
    inlier_points = points[inlier_mask]
    forward_span = float(np.ptp(inlier_points[:, 0]))
    lateral_span = float(np.ptp(inlier_points[:, 1]))
    confidence = _candidate_confidence(ratio, rmse, cfg.maximum_rmse_m)
    candidate = GroundPlane(
        normal_vehicle_xyz=tuple(float(value) for value in normal),
        offset_m=float(offset),
        confidence=confidence,
        source=cfg.source,
    )
    checks = {
        "minimum_roi_points": len(points) >= cfg.minimum_points,
        "minimum_inliers": inlier_count >= cfg.minimum_inliers,
        "minimum_inlier_ratio": ratio >= cfg.minimum_inlier_ratio,
        "residual_rmse": rmse <= cfg.maximum_rmse_m,
        "residual_p95": p95 <= cfg.maximum_p95_residual_m,
        "forward_coverage": forward_span >= cfg.minimum_forward_span_m,
        "lateral_coverage": lateral_span >= cfg.minimum_lateral_span_m,
        "maximum_tilt": candidate.tilt_deg <= cfg.maximum_tilt_deg,
        "maximum_abs_offset": abs(candidate.offset_m) <= cfg.maximum_abs_offset_m,
        "minimum_confidence": confidence >= cfg.minimum_confidence,
    }
    plane = candidate if all(checks.values()) else None
    if plane is not None:
        plane.validate(
            maximum_tilt_deg=cfg.maximum_tilt_deg,
            maximum_abs_offset_m=cfg.maximum_abs_offset_m,
            minimum_confidence=cfg.minimum_confidence,
        )
    return GroundPlaneEstimate(
        candidate_plane=candidate,
        plane=plane,
        input_points=input_count,
        roi_points=len(points),
        inliers=inlier_count,
        inlier_ratio=ratio,
        residual_rmse_m=rmse,
        residual_p95_m=p95,
        forward_span_m=forward_span,
        lateral_span_m=lateral_span,
        checks=checks,
    )
