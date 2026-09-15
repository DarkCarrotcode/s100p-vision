from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Iterable

from .ground_localizer import GroundCalibration
from .protocol import Detection, FrameDetections, ImageInfo
from .tracker import CandidateDetection
from .vendor_runtime.pose_buffer import PoseBuffer, PoseUnavailableError


PROTOCOL = "cleaner.vision-obstacle-footprints/1.0"
_TRACK_ID = re.compile(r"^track-[0-9]{6,}$")


@dataclass(frozen=True)
class ObstacleFootprint:
    track_id: str
    class_id: int
    class_name: str
    score: float
    dynamic: bool
    points_map_xy_m: tuple[tuple[float, float], ...]
    position_method: str
    confidence: float

    def validate(self) -> None:
        if not _TRACK_ID.fullmatch(self.track_id):
            raise ValueError("obstacle footprint track_id is invalid")
        if not isinstance(self.class_id, int) or isinstance(self.class_id, bool) or self.class_id < 0:
            raise ValueError("obstacle footprint class_id is invalid")
        if not self.class_name.strip():
            raise ValueError("obstacle footprint class_name is empty")
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("obstacle footprint score must be in [0, 1]")
        if type(self.dynamic) is not bool:
            raise ValueError("obstacle footprint dynamic must be boolean")
        if len(self.points_map_xy_m) < 3:
            raise ValueError("obstacle footprint needs at least three ground contacts")
        for point in self.points_map_xy_m:
            if len(point) != 2 or not all(math.isfinite(value) for value in point):
                raise ValueError("obstacle footprint map points must be finite XY pairs")
        if not self.position_method.strip() or self.position_method == "not_localized":
            raise ValueError("obstacle footprint requires a real localization method")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("obstacle footprint confidence must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": float(self.score),
            "dynamic": self.dynamic,
            "points_map_xy_m": [list(point) for point in self.points_map_xy_m],
            "position_method": self.position_method,
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class ObstacleFootprintFrame:
    source: str
    frame_id: str
    frame_seq: int
    capture_monotonic_ns: int
    model_sha256: str
    footprints: tuple[ObstacleFootprint, ...]
    protocol: str = PROTOCOL

    def validate(self, event: FrameDetections | None = None) -> None:
        if self.protocol != PROTOCOL:
            raise ValueError("unsupported obstacle-footprint protocol")
        if not self.source.strip() or not self.frame_id.strip():
            raise ValueError("obstacle-footprint source/frame_id is empty")
        if (
            not isinstance(self.frame_seq, int)
            or isinstance(self.frame_seq, bool)
            or self.frame_seq < 0
            or not isinstance(self.capture_monotonic_ns, int)
            or isinstance(self.capture_monotonic_ns, bool)
            or self.capture_monotonic_ns < 0
        ):
            raise ValueError("obstacle-footprint frame clocks are invalid")
        if not re.fullmatch(r"[0-9a-f]{64}", self.model_sha256):
            raise ValueError("obstacle-footprint frame requires model SHA-256")
        seen: set[str] = set()
        event_by_track = {item.track_id: item for item in event.detections} if event else {}
        for footprint in self.footprints:
            footprint.validate()
            if footprint.track_id in seen:
                raise ValueError("obstacle-footprint track IDs must be unique")
            seen.add(footprint.track_id)
            if event is not None:
                detection = event_by_track.get(footprint.track_id)
                if detection is None:
                    raise ValueError("obstacle footprint is not bound to an event detection")
                if (
                    footprint.class_id != detection.class_id
                    or footprint.class_name != detection.class_name
                    or not math.isclose(footprint.score, detection.score, abs_tol=1e-9)
                ):
                    raise ValueError("obstacle footprint identity differs from event detection")
        if event is not None:
            event.validate()
            if not event.model.sha256:
                raise ValueError("bound detection event has no model SHA-256")
            if (
                self.source != event.source
                or self.frame_id != event.frame_id
                or self.frame_seq != event.frame_seq
                or self.capture_monotonic_ns != event.capture_monotonic_ns
                or self.model_sha256 != event.model.sha256
            ):
                raise ValueError("obstacle-footprint frame does not bind the exact detection event")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "protocol": self.protocol,
            "source": self.source,
            "frame_id": self.frame_id,
            "frame_seq": self.frame_seq,
            "capture_monotonic_ns": self.capture_monotonic_ns,
            "model_sha256": self.model_sha256,
            "footprints": [item.to_dict() for item in self.footprints],
            "free_space_inferred": False,
            "motion_authorized": False,
        }


class CalibratedObstacleFootprintProjector:
    """Project only the lower segmentation silhouette into map coordinates."""

    def __init__(
        self,
        calibration: GroundCalibration,
        pose_buffer: PoseBuffer,
        *,
        minimum_confidence: float = 0.70,
        minimum_valid_contact_fraction: float = 0.60,
        minimum_contact_points: int = 3,
        maximum_contact_points: int = 17,
        require_segmentation_polygon: bool = True,
        maximum_interpolation_gap_s: float = 0.20,
        maximum_extrapolation_s: float = 0.05,
    ) -> None:
        calibration.validate(
            maximum_p95_error_m=0.15,
            maximum_max_error_m=0.30,
            minimum_validation_points=4,
        )
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum footprint confidence must be in [0, 1]")
        if not 0.0 <= minimum_valid_contact_fraction <= 1.0:
            raise ValueError("minimum valid contact fraction must be in [0, 1]")
        if minimum_contact_points < 3 or maximum_contact_points < minimum_contact_points:
            raise ValueError("footprint contact point limits are invalid")
        if maximum_interpolation_gap_s <= 0 or maximum_extrapolation_s < 0:
            raise ValueError("footprint pose time limits are invalid")
        self.calibration = calibration
        self.pose_buffer = pose_buffer
        self.minimum_confidence = float(minimum_confidence)
        self.minimum_valid_contact_fraction = float(minimum_valid_contact_fraction)
        self.minimum_contact_points = int(minimum_contact_points)
        self.maximum_contact_points = int(maximum_contact_points)
        self.require_segmentation_polygon = bool(require_segmentation_polygon)
        self.maximum_interpolation_gap_s = float(maximum_interpolation_gap_s)
        self.maximum_extrapolation_s = float(maximum_extrapolation_s)

    def project(
        self,
        detection: Detection,
        candidate: CandidateDetection,
        *,
        image_width: int,
        image_height: int,
        capture_monotonic_ns: int,
        dynamic: bool,
    ) -> tuple[ObstacleFootprint | None, str]:
        detection.validate(ImageInfo(image_width, image_height))
        candidate.validate()
        if (
            detection.class_id != candidate.class_id
            or detection.class_name != candidate.class_name
            or not math.isclose(detection.score, candidate.score, abs_tol=1e-9)
            or detection.bbox_xyxy_px != candidate.bbox_xyxy_px
        ):
            raise ValueError("tracked detection and raw candidate are not the same observation")
        camera = self.calibration.camera
        if (image_width, image_height) != (camera.width, camera.height):
            return None, "calibration_resolution_mismatch"
        if self.require_segmentation_polygon and len(candidate.polygon_xy_px) < 3:
            return None, "segmentation_polygon_required"
        raw_pixels = candidate.contact_band_pixels(self.maximum_contact_points)
        pixels = camera.filter_excluded_pixels(raw_pixels)
        if len(pixels) < self.minimum_contact_points:
            return None, "too_few_visible_contact_pixels"
        vehicle_points = camera.pixels_to_vehicle_ground(
            pixels, self.calibration.ground_plane
        )
        valid_fraction = len(vehicle_points) / len(pixels)
        if (
            len(vehicle_points) < self.minimum_contact_points
            or valid_fraction < self.minimum_valid_contact_fraction
        ):
            return None, "insufficient_valid_ground_contacts"
        capture_s = capture_monotonic_ns / 1_000_000_000.0
        try:
            lookup = self.pose_buffer.lookup(capture_s)
        except PoseUnavailableError:
            return None, "synchronized_map_pose_unavailable"
        if lookup.bracket_gap_s > self.maximum_interpolation_gap_s:
            return None, "map_pose_interpolation_gap_too_large"
        if lookup.extrapolation_s > self.maximum_extrapolation_s:
            return None, "map_pose_extrapolation_too_large"
        temporal_penalty = min(
            0.20,
            lookup.bracket_gap_s / self.maximum_interpolation_gap_s * 0.10
            + (
                lookup.extrapolation_s / self.maximum_extrapolation_s * 0.10
                if self.maximum_extrapolation_s > 0 else 0.0
            ),
        )
        confidence = min(
            detection.score,
            self.calibration.ground_plane.confidence,
            max(0.0, 1.0 - self.calibration.validation_p95_error_m - temporal_penalty),
        )
        if confidence < self.minimum_confidence:
            return None, "localized_footprint_confidence_too_low"
        footprint = ObstacleFootprint(
            track_id=detection.track_id,
            class_id=detection.class_id,
            class_name=detection.class_name,
            score=detection.score,
            dynamic=dynamic,
            points_map_xy_m=tuple(
                lookup.pose.vehicle_to_map(point) for point in vehicle_points
            ),
            position_method=f"segmentation_lower_envelope+ground_intersection+pose_{lookup.method}",
            confidence=confidence,
        )
        footprint.validate()
        return footprint, "accepted"

    def project_frame(
        self,
        event: FrameDetections,
        candidates: Iterable[CandidateDetection],
        *,
        static_classes: Iterable[str],
        dynamic_classes: Iterable[str],
    ) -> tuple[ObstacleFootprintFrame, dict[str, int]]:
        event.validate()
        if not event.model.sha256:
            raise ValueError("obstacle projection requires model SHA-256")
        raw = tuple(candidates)
        if len(raw) != len(event.detections):
            raise ValueError("raw candidates must preserve event detection order and count")
        static = frozenset(static_classes)
        dynamic = frozenset(dynamic_classes)
        if static & dynamic:
            raise ValueError("static and dynamic obstacle classes must be disjoint")
        footprints: list[ObstacleFootprint] = []
        rejected: dict[str, int] = {}
        for detection, candidate in zip(event.detections, raw):
            if detection.class_name not in static | dynamic:
                continue
            footprint, reason = self.project(
                detection,
                candidate,
                image_width=event.image.width,
                image_height=event.image.height,
                capture_monotonic_ns=event.capture_monotonic_ns,
                dynamic=detection.class_name in dynamic,
            )
            if footprint is None:
                rejected[reason] = rejected.get(reason, 0) + 1
            else:
                footprints.append(footprint)
        frame = ObstacleFootprintFrame(
            source=event.source,
            frame_id=event.frame_id,
            frame_seq=event.frame_seq,
            capture_monotonic_ns=event.capture_monotonic_ns,
            model_sha256=event.model.sha256,
            footprints=tuple(footprints),
        )
        frame.validate(event)
        return frame, rejected
