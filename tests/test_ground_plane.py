from __future__ import annotations

import math

import pytest

from sanitation_vision.geometry import GroundPlane
from sanitation_vision.ground_plane import (
    GroundPlaneBuffer,
    GroundPlaneBufferConfig,
    GroundPlaneUnavailableError,
)


def plane(tilt_deg: float, *, confidence: float = 0.95, source: str = "lidar_plane") -> GroundPlane:
    angle = math.radians(tilt_deg)
    return GroundPlane(
        (-math.sin(angle), 0.0, math.cos(angle)),
        confidence=confidence,
        source=source,
    )


def test_plane_normal_and_offset_interpolate_at_camera_time() -> None:
    buffer = GroundPlaneBuffer()
    buffer.add(1.0, plane(0.0))
    buffer.add(1.1, GroundPlane(
        plane(4.0).normal_vehicle_xyz,
        offset_m=0.02,
        confidence=0.90,
        source="lidar_plane",
    ))
    result = buffer.lookup(1.05)
    assert result.method == "interpolated"
    assert result.plane.tilt_deg == pytest.approx(2.0)
    assert result.plane.offset_m == pytest.approx(0.01)
    assert result.plane.confidence == pytest.approx(0.90)


def test_short_plane_extrapolation_is_bounded() -> None:
    buffer = GroundPlaneBuffer()
    buffer.add(0.0, plane(0.0))
    buffer.add(0.1, plane(2.0))
    result = buffer.lookup(0.14)
    assert result.method == "extrapolated"
    assert result.plane.tilt_deg == pytest.approx(2.8)
    with pytest.raises(GroundPlaneUnavailableError, match="newer"):
        buffer.lookup(0.16)


def test_large_gap_low_confidence_tilt_and_jump_are_rejected() -> None:
    gap = GroundPlaneBuffer(GroundPlaneBufferConfig(maximum_interpolation_gap_s=0.1))
    gap.add(0.0, plane(0.0))
    gap.add(0.2, plane(1.0))
    with pytest.raises(GroundPlaneUnavailableError, match="bracket gap"):
        gap.lookup(0.1)
    with pytest.raises(ValueError, match="confidence"):
        GroundPlaneBuffer().add(0.0, plane(0.0, confidence=0.5))
    with pytest.raises(ValueError, match="tilt"):
        GroundPlaneBuffer().add(0.0, plane(25.0))
    jump = GroundPlaneBuffer(GroundPlaneBufferConfig(maximum_normal_rate_deg_s=10.0))
    jump.add(0.0, plane(0.0))
    with pytest.raises(ValueError, match="deg/s"):
        jump.add(0.1, plane(3.0))


def test_raw_imu_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="raw IMU"):
        GroundPlaneBuffer().add(0.0, plane(0.0, source="absolute_imu_attitude"))
