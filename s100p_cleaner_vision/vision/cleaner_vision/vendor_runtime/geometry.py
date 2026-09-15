from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Pose2D:
    """Vehicle pose in map coordinates: x forward/east, y left/north."""

    x_m: float = 0.0
    y_m: float = 0.0
    yaw_deg: float = 0.0

    def vehicle_to_map(self, point_xy: Iterable[float]) -> tuple[float, float]:
        x, y = (float(v) for v in point_xy)
        yaw = math.radians(self.yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        return self.x_m + c * x - s * y, self.y_m + s * x + c * y


@dataclass(frozen=True)
class GroundPlane:
    """Local road plane expressed in vehicle/body coordinates.

    The plane equation is ``normal dot point + offset_m = 0``.  The unit
    normal points toward the camera/vehicle roof.  A flat road through the
    vehicle navigation origin is therefore ``(0, 0, 1), offset=0``.
    """

    normal_vehicle_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_m: float = 0.0
    confidence: float = 1.0
    source: str = "calibrated_flat"

    @classmethod
    def from_dict(cls, value: dict) -> "GroundPlane":
        normal = value.get("normal_vehicle_xyz", (0.0, 0.0, 1.0))
        return cls(
            normal_vehicle_xyz=tuple(float(item) for item in normal),
            offset_m=float(value.get("offset_m", 0.0)),
            confidence=float(value.get("confidence", 1.0)),
            source=str(value.get("source", "")),
        )

    def to_dict(self) -> dict:
        return {
            "normal_vehicle_xyz": list(self.normal_vehicle_xyz),
            "offset_m": self.offset_m,
            "confidence": self.confidence,
            "source": self.source,
        }

    @property
    def normal(self) -> np.ndarray:
        return np.asarray(self.normal_vehicle_xyz, dtype=np.float64)

    @property
    def tilt_deg(self) -> float:
        return math.degrees(math.acos(float(np.clip(self.normal[2], -1.0, 1.0))))

    def validate(
        self,
        *,
        maximum_tilt_deg: float = 89.0,
        maximum_abs_offset_m: float = 0.50,
        minimum_confidence: float = 0.0,
    ) -> None:
        normal = self.normal
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("ground-plane normal must contain three finite values")
        if not math.isclose(float(np.linalg.norm(normal)), 1.0, rel_tol=0.0, abs_tol=1e-5):
            raise ValueError("ground-plane normal must be unit length")
        if not math.isfinite(self.offset_m) or abs(self.offset_m) > maximum_abs_offset_m:
            raise ValueError("ground-plane offset exceeds the configured limit")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ground-plane confidence must be in [0, 1]")
        if self.confidence < minimum_confidence:
            raise ValueError("ground-plane confidence is below the configured minimum")
        if not self.source:
            raise ValueError("ground-plane source must be explicit")
        if self.source in {"imu", "raw_imu", "absolute_imu_attitude"}:
            raise ValueError("raw IMU attitude alone cannot determine the local road plane")
        if self.tilt_deg > maximum_tilt_deg + 1e-9:
            raise ValueError("ground-plane tilt exceeds the configured limit")


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera and ground-plane extrinsics.

    Camera frame: x right, y down, z optical forward.
    Vehicle frame: x forward, y left, z up.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_height_m: float
    pitch_down_deg: float
    max_ground_range_m: float = 25.0
    rotation_camera_to_vehicle: tuple[tuple[float, float, float], ...] | None = None
    translation_camera_to_vehicle_m: tuple[float, float, float] | None = None
    excluded_image_polygons: tuple[tuple[tuple[float, float], ...], ...] = ()

    @classmethod
    def from_dict(cls, value: dict) -> "CameraModel":
        known = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        if "rotation_camera_to_vehicle" in known:
            known["rotation_camera_to_vehicle"] = tuple(
                tuple(float(item) for item in row)
                for row in known["rotation_camera_to_vehicle"]
            )
        if "translation_camera_to_vehicle_m" in known:
            known["translation_camera_to_vehicle_m"] = tuple(
                float(item) for item in known["translation_camera_to_vehicle_m"]
            )
        if "excluded_image_polygons" in known:
            known["excluded_image_polygons"] = tuple(
                tuple((float(point[0]), float(point[1])) for point in polygon)
                for polygon in known["excluded_image_polygons"]
            )
        return cls(**known)

    def extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        """Return camera-to-vehicle rotation and camera origin in vehicle axes."""
        if self.rotation_camera_to_vehicle is not None:
            return (
                np.asarray(self.rotation_camera_to_vehicle, dtype=np.float64),
                np.asarray(self.translation_camera_to_vehicle_m, dtype=np.float64),
            )
        pitch = math.radians(self.pitch_down_deg)
        rotation = np.asarray(
            [
                [0.0, -math.sin(pitch), math.cos(pitch)],
                [-1.0, 0.0, 0.0],
                [0.0, -math.cos(pitch), -math.sin(pitch)],
            ],
            dtype=np.float64,
        )
        origin = np.asarray([0.0, 0.0, self.camera_height_m], dtype=np.float64)
        return rotation, origin

    def to_dict(self) -> dict:
        payload = {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "camera_height_m": self.camera_height_m,
            "pitch_down_deg": self.pitch_down_deg,
            "max_ground_range_m": self.max_ground_range_m,
        }
        if self.rotation_camera_to_vehicle is not None:
            payload["rotation_camera_to_vehicle"] = [
                list(row) for row in self.rotation_camera_to_vehicle
            ]
            payload["translation_camera_to_vehicle_m"] = list(
                self.translation_camera_to_vehicle_m
            )
        if self.excluded_image_polygons:
            payload["excluded_image_polygons"] = [
                [list(point) for point in polygon]
                for polygon in self.excluded_image_polygons
            ]
        return payload

    def is_pixel_excluded(self, u: float, v: float) -> bool:
        point = (float(u), float(v))
        return any(_point_in_polygon_or_boundary(point, polygon) for polygon in self.excluded_image_polygons)

    def filter_excluded_pixels(
        self, points: Iterable[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        return [
            (float(u), float(v))
            for u, v in points
            if not self.is_pixel_excluded(float(u), float(v))
        ]

    def pixel_to_vehicle_ground(
        self, u: float, v: float, ground_plane: GroundPlane | None = None
    ) -> tuple[float, float] | None:
        plane = ground_plane or GroundPlane()
        plane.validate()
        points = self._pixels_to_vehicle_ground_validated([(u, v)], plane)
        return None if not points else points[0]

    def vehicle_ground_to_pixel(
        self, x_m: float, y_m: float, ground_plane: GroundPlane | None = None
    ) -> tuple[float, float] | None:
        """Project a vehicle-frame ground point into the undistorted image."""
        plane = ground_plane or GroundPlane()
        plane.validate()
        if abs(plane.normal[2]) <= 1e-9:
            return None
        z_m = -(
            float(plane.normal[0]) * float(x_m)
            + float(plane.normal[1]) * float(y_m)
            + plane.offset_m
        ) / float(plane.normal[2])
        rotation, origin = self.extrinsics()
        ray_vehicle = np.asarray([float(x_m), float(y_m), z_m], dtype=np.float64) - origin
        ray_camera = rotation.T @ ray_vehicle
        if ray_camera[2] <= 1e-9:
            return None
        return (
            self.fx * float(ray_camera[0] / ray_camera[2]) + self.cx,
            self.fy * float(ray_camera[1] / ray_camera[2]) + self.cy,
        )

    def pixels_to_vehicle_ground(
        self,
        points: Iterable[tuple[float, float]],
        ground_plane: GroundPlane | None = None,
    ) -> list[tuple[float, float]]:
        plane = ground_plane or GroundPlane()
        plane.validate()
        return self._pixels_to_vehicle_ground_validated(points, plane)

    def _pixels_to_vehicle_ground_validated(
        self,
        points: Iterable[tuple[float, float]],
        plane: GroundPlane,
    ) -> list[tuple[float, float]]:
        pixels = np.asarray([(float(u), float(v)) for u, v in points], dtype=np.float64)
        if pixels.size == 0:
            return []
        if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.all(np.isfinite(pixels)):
            raise ValueError("ground-projection pixels must be finite UV pairs")
        rays_camera = np.column_stack((
            (pixels[:, 0] - self.cx) / self.fx,
            (pixels[:, 1] - self.cy) / self.fy,
            np.ones(len(pixels), dtype=np.float64),
        ))
        rotation, origin = self.extrinsics()
        directions = rays_camera @ rotation.T
        numerator = float(np.dot(plane.normal, origin) + plane.offset_m)
        if numerator <= 1e-6:
            return []
        denominators = directions @ plane.normal
        valid = denominators < -1e-6
        scales = np.zeros(len(pixels), dtype=np.float64)
        scales[valid] = -numerator / denominators[valid]
        valid &= scales > 0.0
        projected = origin[None, :] + directions * scales[:, None]
        distances = np.hypot(projected[:, 0], projected[:, 1])
        valid &= projected[:, 0] > 0.0
        valid &= distances <= self.max_ground_range_m
        return [
            (float(point[0]), float(point[1]))
            for point, keep in zip(projected, valid)
            if bool(keep)
        ]

    def ground_horizon_y(self, ground_plane: GroundPlane | None = None) -> float:
        """Ground-plane horizon row at the principal-point image column."""
        plane = ground_plane or GroundPlane()
        plane.validate()
        rotation, _ = self.extrinsics()
        denominator = float(np.dot(plane.normal, rotation[:, 1]))
        if abs(denominator) <= 1e-12:
            raise ValueError("camera ground horizon is vertical at the principal column")
        normalized_y = -float(np.dot(plane.normal, rotation[:, 2])) / denominator
        return self.cy + self.fy * normalized_y

    def validate(self) -> None:
        values = np.array(
            [self.fx, self.fy, self.cx, self.cy, self.camera_height_m,
             self.pitch_down_deg, self.max_ground_range_m],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("camera parameters must be finite")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if np.any(np.asarray([self.fx, self.fy, self.camera_height_m, self.max_ground_range_m]) <= 0):
            raise ValueError("focal lengths, height and max range must be positive")
        if not (0 <= self.cx <= self.width and 0 <= self.cy <= self.height):
            raise ValueError("principal point lies outside the image")
        if not (0.0 < self.pitch_down_deg < 89.0):
            raise ValueError("pitch_down_deg must be in (0, 89)")
        has_rotation = self.rotation_camera_to_vehicle is not None
        has_translation = self.translation_camera_to_vehicle_m is not None
        if has_rotation != has_translation:
            raise ValueError("full camera extrinsics require both rotation and translation")
        if has_rotation:
            rotation, origin = self.extrinsics()
            if rotation.shape != (3, 3) or origin.shape != (3,):
                raise ValueError("camera extrinsic rotation/translation have invalid dimensions")
            if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(origin)):
                raise ValueError("camera extrinsics must be finite")
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
                raise ValueError("camera extrinsic rotation must be orthonormal")
            if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-5):
                raise ValueError("camera extrinsic rotation determinant must be +1")
            if origin[2] <= 0.0:
                raise ValueError("camera extrinsic origin must be above the ground plane")
        for index, polygon in enumerate(self.excluded_image_polygons):
            _validate_image_polygon(polygon, self.width, self.height, index)


def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_on_segment(
    point: tuple[float, float], a: tuple[float, float], b: tuple[float, float],
) -> bool:
    if abs(_cross(a, b, point)) > 1e-8:
        return False
    return (
        min(a[0], b[0]) - 1e-8 <= point[0] <= max(a[0], b[0]) + 1e-8
        and min(a[1], b[1]) - 1e-8 <= point[1] <= max(a[1], b[1]) + 1e-8
    )


def _point_in_polygon_or_boundary(
    point: tuple[float, float], polygon: tuple[tuple[float, float], ...],
) -> bool:
    inside = False
    for index, a in enumerate(polygon):
        b = polygon[(index + 1) % len(polygon)]
        if _point_on_segment(point, a, b):
            return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            intersection_x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if intersection_x > point[0]:
                inside = not inside
    return inside


def _segments_intersect(
    a: tuple[float, float], b: tuple[float, float],
    c: tuple[float, float], d: tuple[float, float],
) -> bool:
    orientations = (_cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b))
    if orientations[0] * orientations[1] < -1e-10 and orientations[2] * orientations[3] < -1e-10:
        return True
    return any((
        abs(orientations[0]) <= 1e-10 and _point_on_segment(c, a, b),
        abs(orientations[1]) <= 1e-10 and _point_on_segment(d, a, b),
        abs(orientations[2]) <= 1e-10 and _point_on_segment(a, c, d),
        abs(orientations[3]) <= 1e-10 and _point_on_segment(b, c, d),
    ))


def _validate_image_polygon(
    polygon: tuple[tuple[float, float], ...], width: int, height: int, index: int,
) -> None:
    if len(polygon) < 3:
        raise ValueError(f"excluded image polygon {index} requires at least three points")
    values = np.asarray(polygon, dtype=np.float64)
    if values.shape != (len(polygon), 2) or not np.all(np.isfinite(values)):
        raise ValueError(f"excluded image polygon {index} must contain finite UV pairs")
    if np.any(values[:, 0] < 0.0) or np.any(values[:, 0] > width):
        raise ValueError(f"excluded image polygon {index} lies outside image width")
    if np.any(values[:, 1] < 0.0) or np.any(values[:, 1] > height):
        raise ValueError(f"excluded image polygon {index} lies outside image height")
    edge_count = len(polygon)
    for first in range(edge_count):
        a, b = polygon[first], polygon[(first + 1) % edge_count]
        for second in range(first + 1, edge_count):
            if second in {first, (first + 1) % edge_count} or (second + 1) % edge_count == first:
                continue
            c, d = polygon[second], polygon[(second + 1) % edge_count]
            if _segments_intersect(a, b, c, d):
                raise ValueError(f"excluded image polygon {index} is self-intersecting")
    area_twice = sum(
        a[0] * b[1] - b[0] * a[1]
        for a, b in zip(polygon, (*polygon[1:], polygon[0]))
    )
    if abs(area_twice) <= 1e-8:
        raise ValueError(f"excluded image polygon {index} is degenerate")
