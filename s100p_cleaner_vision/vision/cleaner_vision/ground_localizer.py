from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .protocol import Position
from .tracker import CandidateDetection
from .vendor_runtime.geometry import CameraModel, GroundPlane
from .vendor_runtime.pose_buffer import PoseBuffer, PoseUnavailableError


CALIBRATION_PROTOCOL = "cleaner.camera-ground-calibration/1.0"


@dataclass(frozen=True)
class GroundCalibration:
    camera: CameraModel
    ground_plane: GroundPlane
    source_name: str
    source_sha256: str
    validation_mean_error_m: float
    validation_p95_error_m: float
    validation_max_error_m: float
    validation_points: int

    def validate(
        self,
        *,
        maximum_p95_error_m: float,
        maximum_max_error_m: float,
        minimum_validation_points: int,
    ) -> None:
        self.camera.validate()
        self.ground_plane.validate()
        if not self.source_name.strip():
            raise ValueError("calibration source_name must be non-empty")
        if len(self.source_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.source_sha256
        ):
            raise ValueError("calibration requires a lowercase SHA-256")
        errors = (
            self.validation_mean_error_m,
            self.validation_p95_error_m,
            self.validation_max_error_m,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in errors):
            raise ValueError("calibration validation errors must be finite and nonnegative")
        if not (
            self.validation_mean_error_m
            <= self.validation_p95_error_m
            <= self.validation_max_error_m
        ):
            raise ValueError("calibration error statistics are inconsistent")
        if (
            not isinstance(self.validation_points, int)
            or isinstance(self.validation_points, bool)
            or self.validation_points < minimum_validation_points
        ):
            raise ValueError("calibration has too few independent validation points")
        if self.validation_p95_error_m > maximum_p95_error_m:
            raise ValueError("calibration P95 error exceeds localization policy")
        if self.validation_max_error_m > maximum_max_error_m:
            raise ValueError("calibration maximum error exceeds localization policy")

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        maximum_p95_error_m: float = 0.15,
        maximum_max_error_m: float = 0.30,
        minimum_validation_points: int = 4,
    ) -> "GroundCalibration":
        source = Path(path).resolve()
        raw_bytes = source.read_bytes()
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("camera calibration is not valid UTF-8 JSON") from exc
        if not isinstance(payload, dict) or payload.get("protocol") != CALIBRATION_PROTOCOL:
            raise ValueError("unsupported camera calibration protocol")
        required = {
            "protocol", "source_name", "camera", "ground_plane", "validation",
        }
        if set(payload) != required:
            raise ValueError("camera calibration fields are incomplete or unknown")
        validation = payload["validation"]
        if not isinstance(validation, dict) or set(validation) != {
            "mean_error_m", "p95_error_m", "max_error_m", "independent_points",
        }:
            raise ValueError("camera calibration validation record is invalid")
        result = cls(
            camera=CameraModel.from_dict(payload["camera"]),
            ground_plane=GroundPlane.from_dict(payload["ground_plane"]),
            source_name=str(payload["source_name"]),
            source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            validation_mean_error_m=float(validation["mean_error_m"]),
            validation_p95_error_m=float(validation["p95_error_m"]),
            validation_max_error_m=float(validation["max_error_m"]),
            validation_points=validation["independent_points"],
        )
        result.validate(
            maximum_p95_error_m=maximum_p95_error_m,
            maximum_max_error_m=maximum_max_error_m,
            minimum_validation_points=minimum_validation_points,
        )
        return result


class CalibratedGroundLocalizer:
    """Project a bbox ground-contact pixel through calibrated geometry and pose."""

    def __init__(
        self,
        calibration: GroundCalibration,
        pose_buffer: PoseBuffer,
        *,
        minimum_position_confidence: float = 0.70,
        maximum_interpolation_gap_s: float = 0.20,
        maximum_extrapolation_s: float = 0.05,
        maximum_calibration_p95_error_m: float = 0.15,
        maximum_calibration_max_error_m: float = 0.30,
        minimum_calibration_validation_points: int = 4,
    ) -> None:
        if not 0.0 <= minimum_position_confidence <= 1.0:
            raise ValueError("minimum position confidence must be in [0, 1]")
        if maximum_interpolation_gap_s <= 0.0 or maximum_extrapolation_s < 0.0:
            raise ValueError("pose time limits are invalid")
        if (
            maximum_calibration_p95_error_m < 0.0
            or maximum_calibration_max_error_m < maximum_calibration_p95_error_m
            or minimum_calibration_validation_points < 4
        ):
            raise ValueError("calibration acceptance policy is invalid")
        calibration.validate(
            maximum_p95_error_m=maximum_calibration_p95_error_m,
            maximum_max_error_m=maximum_calibration_max_error_m,
            minimum_validation_points=minimum_calibration_validation_points,
        )
        self.calibration = calibration
        self.pose_buffer = pose_buffer
        self.minimum_position_confidence = float(minimum_position_confidence)
        self.maximum_interpolation_gap_s = float(maximum_interpolation_gap_s)
        self.maximum_extrapolation_s = float(maximum_extrapolation_s)

    def locate(
        self,
        detection: CandidateDetection,
        *,
        image_width: int,
        image_height: int,
        capture_monotonic_ns: int,
    ) -> Position:
        detection.validate()
        camera = self.calibration.camera
        if (image_width, image_height) != (camera.width, camera.height):
            return Position.invalid("calibration_resolution_mismatch")
        x1, _y1, x2, y2 = detection.bbox_xyxy_px
        u, v = (x1 + x2) / 2.0, y2
        if camera.is_pixel_excluded(u, v):
            return Position.invalid("contact_pixel_excluded")
        vehicle_point = camera.pixel_to_vehicle_ground(
            u, v, self.calibration.ground_plane
        )
        if vehicle_point is None:
            return Position.invalid("ground_ray_has_no_valid_intersection")
        capture_s = capture_monotonic_ns / 1_000_000_000.0
        try:
            lookup = self.pose_buffer.lookup(capture_s)
        except PoseUnavailableError:
            return Position.invalid("synchronized_map_pose_unavailable")
        if lookup.bracket_gap_s > self.maximum_interpolation_gap_s:
            return Position.invalid("map_pose_interpolation_gap_too_large")
        if lookup.extrapolation_s > self.maximum_extrapolation_s:
            return Position.invalid("map_pose_extrapolation_too_large")
        map_x, map_y = lookup.pose.vehicle_to_map(vehicle_point)
        temporal_penalty = min(
            0.20,
            lookup.bracket_gap_s / max(self.maximum_interpolation_gap_s, 1e-9) * 0.10
            + lookup.extrapolation_s / max(self.maximum_extrapolation_s, 1e-9) * 0.10
            if self.maximum_extrapolation_s > 0.0
            else 0.0,
        )
        confidence = min(
            detection.score,
            self.calibration.ground_plane.confidence,
            max(0.0, 1.0 - self.calibration.validation_p95_error_m - temporal_penalty),
        )
        if confidence < self.minimum_position_confidence:
            return Position.invalid("localized_position_confidence_too_low")
        return Position(
            valid=True,
            frame="map",
            x_m=map_x,
            y_m=map_y,
            z_m=0.0,
            method=f"calibrated_ground_intersection+pose_{lookup.method}",
            confidence=confidence,
        )
