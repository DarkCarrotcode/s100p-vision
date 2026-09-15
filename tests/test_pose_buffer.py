from __future__ import annotations

import pytest

from sanitation_vision.geometry import Pose2D
from sanitation_vision.pose_buffer import (
    PoseBuffer,
    PoseBufferConfig,
    PoseUnavailableError,
    interpolate_pose,
)


def buffer(**overrides) -> PoseBuffer:
    values = PoseBufferConfig().__dict__ | overrides
    return PoseBuffer(PoseBufferConfig(**values))


def test_position_and_yaw_are_interpolated_at_camera_time() -> None:
    poses = buffer()
    poses.add(1.0, Pose2D(0.0, 0.0, 0.0))
    poses.add(1.1, Pose2D(0.2, 0.1, 10.0))
    result = poses.lookup(1.05)
    assert result.method == "interpolated"
    assert result.pose.x_m == pytest.approx(0.1)
    assert result.pose.y_m == pytest.approx(0.05)
    assert result.pose.yaw_deg == pytest.approx(5.0)


def test_heading_interpolation_uses_short_arc_across_wrap() -> None:
    pose = interpolate_pose(Pose2D(yaw_deg=179.0), Pose2D(yaw_deg=-179.0), 0.5)
    assert abs(abs(pose.yaw_deg) - 180.0) < 1e-9


def test_exact_pose_is_returned_without_interpolation() -> None:
    poses = buffer()
    poses.add(2.0, Pose2D(1.0, 2.0, 3.0))
    result = poses.lookup(2.0)
    assert result.method == "exact"
    assert result.pose == Pose2D(1.0, 2.0, 3.0)


def test_short_constant_velocity_extrapolation_is_bounded() -> None:
    poses = buffer(maximum_extrapolation_s=0.05)
    poses.add(0.0, Pose2D(0.0, 0.0, 0.0))
    poses.add(0.1, Pose2D(0.1, 0.0, 10.0))
    result = poses.lookup(0.14)
    assert result.method == "extrapolated"
    assert result.pose.x_m == pytest.approx(0.14)
    assert result.pose.yaw_deg == pytest.approx(14.0)
    with pytest.raises(PoseUnavailableError, match="newer"):
        poses.lookup(0.16)


def test_interpolation_across_large_odom_gap_is_rejected() -> None:
    poses = buffer(maximum_interpolation_gap_s=0.2)
    poses.add(0.0, Pose2D())
    poses.add(0.3, Pose2D(0.3, 0.0, 0.0))
    with pytest.raises(PoseUnavailableError, match="bracket gap"):
        poses.lookup(0.1)


def test_timestamp_before_oldest_pose_is_rejected() -> None:
    poses = buffer()
    poses.add(1.0, Pose2D())
    poses.add(1.1, Pose2D(0.1, 0.0, 0.0))
    with pytest.raises(PoseUnavailableError, match="predates"):
        poses.lookup(0.9)


def test_implausible_linear_and_angular_jumps_are_rejected() -> None:
    linear = buffer(maximum_linear_speed_mps=2.0)
    linear.add(0.0, Pose2D())
    with pytest.raises(ValueError, match="m/s"):
        linear.add(0.1, Pose2D(1.0, 0.0, 0.0))
    angular = buffer(maximum_angular_speed_deg_s=90.0)
    angular.add(0.0, Pose2D())
    with pytest.raises(ValueError, match="deg/s"):
        angular.add(0.1, Pose2D(0.0, 0.0, 20.0))


def test_buffer_capacity_prunes_old_samples() -> None:
    poses = buffer(capacity=2)
    poses.add(0.0, Pose2D())
    poses.add(0.1, Pose2D(0.1, 0.0, 0.0))
    poses.add(0.2, Pose2D(0.2, 0.0, 0.0))
    assert len(poses) == 2
    assert poses.oldest_timestamp_s == pytest.approx(0.1)
