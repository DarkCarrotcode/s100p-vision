from __future__ import annotations

from dataclasses import asdict, dataclass
import bisect
import math

from .geometry import Pose2D


class PoseUnavailableError(RuntimeError):
    """Raised when a camera timestamp cannot be aligned to trustworthy pose data."""


@dataclass(frozen=True)
class PoseBufferConfig:
    capacity: int = 512
    maximum_interpolation_gap_s: float = 0.20
    maximum_extrapolation_s: float = 0.05
    maximum_linear_speed_mps: float = 3.0
    maximum_angular_speed_deg_s: float = 180.0

    def validate(self) -> None:
        if self.capacity < 2:
            raise ValueError("pose buffer capacity must be at least 2")
        values = (
            self.maximum_interpolation_gap_s,
            self.maximum_extrapolation_s,
            self.maximum_linear_speed_mps,
            self.maximum_angular_speed_deg_s,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("pose synchronization limits must be positive and finite")
        if self.maximum_extrapolation_s > self.maximum_interpolation_gap_s:
            raise ValueError("maximum extrapolation cannot exceed interpolation gap")


@dataclass(frozen=True)
class TimedPose:
    timestamp_s: float
    pose: Pose2D


@dataclass(frozen=True)
class PoseLookup:
    timestamp_s: float
    pose: Pose2D
    method: str
    lower_timestamp_s: float
    upper_timestamp_s: float
    bracket_gap_s: float
    extrapolation_s: float

    def to_dict(self) -> dict:
        value = asdict(self)
        value["pose"] = asdict(self.pose)
        return value


def normalize_yaw_deg(value: float) -> float:
    result = (float(value) + 180.0) % 360.0 - 180.0
    return 180.0 if math.isclose(result, -180.0) and value > 0.0 else result


def shortest_yaw_delta_deg(start: float, end: float) -> float:
    return (float(end) - float(start) + 180.0) % 360.0 - 180.0


def interpolate_pose(left: Pose2D, right: Pose2D, fraction: float) -> Pose2D:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("pose interpolation fraction must be in [0, 1]")
    return Pose2D(
        x_m=left.x_m + (right.x_m - left.x_m) * fraction,
        y_m=left.y_m + (right.y_m - left.y_m) * fraction,
        yaw_deg=normalize_yaw_deg(
            left.yaw_deg + shortest_yaw_delta_deg(left.yaw_deg, right.yaw_deg) * fraction
        ),
    )


class PoseBuffer:
    """Strict monotonic odometry buffer for camera-time pose lookup."""

    def __init__(self, config: PoseBufferConfig | None = None):
        self.config = config or PoseBufferConfig()
        self.config.validate()
        self._samples: list[TimedPose] = []

    @staticmethod
    def _validate(timestamp_s: float, pose: Pose2D) -> tuple[float, Pose2D]:
        timestamp = float(timestamp_s)
        values = (timestamp, float(pose.x_m), float(pose.y_m), float(pose.yaw_deg))
        if not all(math.isfinite(value) for value in values) or timestamp < 0.0:
            raise ValueError("pose timestamps and values must be finite and timestamp nonnegative")
        return timestamp, Pose2D(float(pose.x_m), float(pose.y_m), normalize_yaw_deg(pose.yaw_deg))

    def add(self, timestamp_s: float, pose: Pose2D) -> None:
        timestamp, normalized = self._validate(timestamp_s, pose)
        if self._samples and timestamp <= self._samples[-1].timestamp_s:
            raise ValueError("pose timestamps must be strictly increasing")
        if self._samples:
            previous = self._samples[-1]
            elapsed = timestamp - previous.timestamp_s
            linear_speed = math.dist(
                (previous.pose.x_m, previous.pose.y_m),
                (normalized.x_m, normalized.y_m),
            ) / elapsed
            angular_speed = abs(
                shortest_yaw_delta_deg(previous.pose.yaw_deg, normalized.yaw_deg)
            ) / elapsed
            if linear_speed > self.config.maximum_linear_speed_mps:
                raise ValueError(
                    f"pose jump implies {linear_speed:.3f} m/s, above configured limit"
                )
            if angular_speed > self.config.maximum_angular_speed_deg_s:
                raise ValueError(
                    f"pose jump implies {angular_speed:.3f} deg/s, above configured limit"
                )
        self._samples.append(TimedPose(timestamp, normalized))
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

    def lookup(self, timestamp_s: float) -> PoseLookup:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("camera timestamp must be nonnegative and finite")
        if not self._samples:
            raise PoseUnavailableError("pose buffer is empty")
        times = [sample.timestamp_s for sample in self._samples]
        index = bisect.bisect_left(times, timestamp)
        if index < len(times) and math.isclose(times[index], timestamp, abs_tol=1e-12):
            sample = self._samples[index]
            return PoseLookup(timestamp, sample.pose, "exact", timestamp, timestamp, 0.0, 0.0)
        if index == 0:
            raise PoseUnavailableError("camera timestamp predates the oldest buffered pose")
        if index < len(self._samples):
            left, right = self._samples[index - 1], self._samples[index]
            gap = right.timestamp_s - left.timestamp_s
            if gap > self.config.maximum_interpolation_gap_s:
                raise PoseUnavailableError(
                    f"pose bracket gap {gap:.6f}s exceeds interpolation limit"
                )
            fraction = (timestamp - left.timestamp_s) / gap
            return PoseLookup(
                timestamp,
                interpolate_pose(left.pose, right.pose, fraction),
                "interpolated",
                left.timestamp_s,
                right.timestamp_s,
                gap,
                0.0,
            )
        newest = self._samples[-1]
        extrapolation = timestamp - newest.timestamp_s
        if extrapolation > self.config.maximum_extrapolation_s:
            raise PoseUnavailableError(
                f"camera timestamp is {extrapolation:.6f}s newer than the latest pose"
            )
        if len(self._samples) < 2:
            raise PoseUnavailableError("two poses are required for constant-velocity extrapolation")
        previous = self._samples[-2]
        gap = newest.timestamp_s - previous.timestamp_s
        if gap > self.config.maximum_interpolation_gap_s:
            raise PoseUnavailableError("latest pose pair is too widely spaced for extrapolation")
        factor = extrapolation / gap
        pose = Pose2D(
            x_m=newest.pose.x_m + (newest.pose.x_m - previous.pose.x_m) * factor,
            y_m=newest.pose.y_m + (newest.pose.y_m - previous.pose.y_m) * factor,
            yaw_deg=normalize_yaw_deg(
                newest.pose.yaw_deg
                + shortest_yaw_delta_deg(previous.pose.yaw_deg, newest.pose.yaw_deg) * factor
            ),
        )
        return PoseLookup(
            timestamp,
            pose,
            "extrapolated",
            previous.timestamp_s,
            newest.timestamp_s,
            gap,
            extrapolation,
        )
