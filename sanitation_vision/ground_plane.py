from __future__ import annotations

from dataclasses import asdict, dataclass
import bisect
import math

import numpy as np

from .geometry import GroundPlane


class GroundPlaneUnavailableError(RuntimeError):
    """Raised when a camera time cannot be aligned to a trustworthy road plane."""


@dataclass(frozen=True)
class GroundPlaneBufferConfig:
    capacity: int = 512
    maximum_interpolation_gap_s: float = 0.20
    maximum_extrapolation_s: float = 0.05
    maximum_normal_rate_deg_s: float = 90.0
    maximum_tilt_deg: float = 20.0
    maximum_abs_offset_m: float = 0.30
    minimum_confidence: float = 0.80

    def validate(self) -> None:
        if self.capacity < 2:
            raise ValueError("ground-plane buffer capacity must be at least 2")
        positive = (
            self.maximum_interpolation_gap_s,
            self.maximum_extrapolation_s,
            self.maximum_normal_rate_deg_s,
            self.maximum_tilt_deg,
            self.maximum_abs_offset_m,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("ground-plane synchronization limits must be positive and finite")
        if self.maximum_extrapolation_s > self.maximum_interpolation_gap_s:
            raise ValueError("maximum extrapolation cannot exceed interpolation gap")
        if not math.isfinite(self.minimum_confidence) or not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("minimum ground-plane confidence must be in [0, 1]")


@dataclass(frozen=True)
class TimedGroundPlane:
    timestamp_s: float
    plane: GroundPlane


@dataclass(frozen=True)
class GroundPlaneLookup:
    timestamp_s: float
    plane: GroundPlane
    method: str
    lower_timestamp_s: float
    upper_timestamp_s: float
    bracket_gap_s: float
    extrapolation_s: float

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["plane"] = self.plane.to_dict()
        return payload


def _normal_angle_deg(left: GroundPlane, right: GroundPlane) -> float:
    dot = float(np.clip(np.dot(left.normal, right.normal), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _rotate_normal(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    """Rotate left toward right on the unit sphere; fraction may exceed one."""

    dot = float(np.clip(np.dot(left, right), -1.0, 1.0))
    angle = math.acos(dot)
    cross = np.cross(left, right)
    norm = float(np.linalg.norm(cross))
    if angle <= 1e-12 or norm <= 1e-12:
        result = left + (right - left) * fraction
        length = float(np.linalg.norm(result))
        if length <= 1e-12:
            raise ValueError("ground-plane normals cannot be antipodal")
        return result / length
    axis = cross / norm
    theta = angle * fraction
    return (
        left * math.cos(theta)
        + np.cross(axis, left) * math.sin(theta)
        + axis * float(np.dot(axis, left)) * (1.0 - math.cos(theta))
    )


def interpolate_ground_plane(left: GroundPlane, right: GroundPlane, fraction: float) -> GroundPlane:
    if not math.isfinite(fraction) or fraction < 0.0:
        raise ValueError("ground-plane interpolation/extrapolation fraction must be non-negative")
    normal = _rotate_normal(left.normal, right.normal, fraction)
    source = left.source if left.source == right.source else f"fused:{left.source}+{right.source}"
    return GroundPlane(
        normal_vehicle_xyz=tuple(float(value) for value in normal),
        offset_m=left.offset_m + (right.offset_m - left.offset_m) * fraction,
        confidence=min(left.confidence, right.confidence),
        source=source,
    )


class GroundPlaneBuffer:
    """Strict monotonic buffer for camera-time local-road-plane lookup."""

    def __init__(self, config: GroundPlaneBufferConfig | None = None):
        self.config = config or GroundPlaneBufferConfig()
        self.config.validate()
        self._samples: list[TimedGroundPlane] = []

    def _validate(self, timestamp_s: float, plane: GroundPlane) -> tuple[float, GroundPlane]:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("ground-plane timestamp must be nonnegative and finite")
        plane.validate(
            maximum_tilt_deg=self.config.maximum_tilt_deg,
            maximum_abs_offset_m=self.config.maximum_abs_offset_m,
            minimum_confidence=self.config.minimum_confidence,
        )
        return timestamp, plane

    def add(self, timestamp_s: float, plane: GroundPlane) -> None:
        timestamp, validated = self._validate(timestamp_s, plane)
        if self._samples and timestamp <= self._samples[-1].timestamp_s:
            raise ValueError("ground-plane timestamps must be strictly increasing")
        if self._samples:
            previous = self._samples[-1]
            rate = _normal_angle_deg(previous.plane, validated) / (timestamp - previous.timestamp_s)
            if rate > self.config.maximum_normal_rate_deg_s:
                raise ValueError(
                    f"ground-plane jump implies {rate:.3f} deg/s, above configured limit"
                )
        self._samples.append(TimedGroundPlane(timestamp, validated))
        if len(self._samples) > self.config.capacity:
            del self._samples[: len(self._samples) - self.config.capacity]

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def oldest_timestamp_s(self) -> float | None:
        return None if not self._samples else self._samples[0].timestamp_s

    @property
    def newest_timestamp_s(self) -> float | None:
        return None if not self._samples else self._samples[-1].timestamp_s

    def lookup(self, timestamp_s: float) -> GroundPlaneLookup:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("camera timestamp must be nonnegative and finite")
        if not self._samples:
            raise GroundPlaneUnavailableError("ground-plane buffer is empty")
        times = [sample.timestamp_s for sample in self._samples]
        index = bisect.bisect_left(times, timestamp)
        if index < len(times) and math.isclose(times[index], timestamp, abs_tol=1e-12):
            sample = self._samples[index]
            return GroundPlaneLookup(timestamp, sample.plane, "exact", timestamp, timestamp, 0.0, 0.0)
        if index == 0:
            raise GroundPlaneUnavailableError("camera timestamp predates the oldest ground plane")
        if index < len(self._samples):
            left, right = self._samples[index - 1], self._samples[index]
            gap = right.timestamp_s - left.timestamp_s
            if gap > self.config.maximum_interpolation_gap_s:
                raise GroundPlaneUnavailableError(
                    f"ground-plane bracket gap {gap:.6f}s exceeds interpolation limit"
                )
            fraction = (timestamp - left.timestamp_s) / gap
            return GroundPlaneLookup(
                timestamp,
                interpolate_ground_plane(left.plane, right.plane, fraction),
                "interpolated",
                left.timestamp_s,
                right.timestamp_s,
                gap,
                0.0,
            )
        newest = self._samples[-1]
        extrapolation = timestamp - newest.timestamp_s
        if extrapolation > self.config.maximum_extrapolation_s:
            raise GroundPlaneUnavailableError(
                f"camera timestamp is {extrapolation:.6f}s newer than the latest ground plane"
            )
        if len(self._samples) < 2:
            raise GroundPlaneUnavailableError("two ground planes are required for extrapolation")
        previous = self._samples[-2]
        gap = newest.timestamp_s - previous.timestamp_s
        if gap > self.config.maximum_interpolation_gap_s:
            raise GroundPlaneUnavailableError("latest ground-plane pair is too widely spaced for extrapolation")
        fraction = 1.0 + extrapolation / gap
        plane = interpolate_ground_plane(previous.plane, newest.plane, fraction)
        self._validate(timestamp, plane)
        return GroundPlaneLookup(
            timestamp,
            plane,
            "extrapolated",
            previous.timestamp_s,
            newest.timestamp_s,
            gap,
            extrapolation,
        )

