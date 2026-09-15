from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Protocol

from .protocol import FrameDetections, ImageInfo, ModelInfo, Position, Timing
from .tracker import CandidateDetection, IouTracker
from .obstacle_footprint import (
    CalibratedObstacleFootprintProjector,
    ObstacleFootprintFrame,
)


class DetectorBackend(Protocol):
    model_info: ModelInfo

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]: ...


class Localizer(Protocol):
    def locate(
        self,
        detection: CandidateDetection,
        *,
        image_width: int,
        image_height: int,
        capture_monotonic_ns: int,
    ) -> Position: ...


@dataclass(frozen=True)
class InvalidLocalizer:
    reason: str = "camera_calibration_or_depth_unavailable"

    def locate(
        self,
        detection: CandidateDetection,
        *,
        image_width: int,
        image_height: int,
        capture_monotonic_ns: int,
    ) -> Position:
        del detection, image_width, image_height, capture_monotonic_ns
        return Position.invalid(self.reason)


class VisionPipeline:
    def __init__(
        self,
        backend: DetectorBackend,
        *,
        source: str = "camera_front",
        frame_id: str = "camera_front_optical_frame",
        tracker: IouTracker | None = None,
        localizer: Localizer | None = None,
        allowed_classes: dict[int, str] | None = None,
    ) -> None:
        self.backend = backend
        self.source = source
        self.frame_id = frame_id
        self.tracker = tracker or IouTracker()
        self.localizer = localizer or InvalidLocalizer()
        self.allowed_classes = allowed_classes
        self._last_frame_seq = -1
        self._last_capture_ns = -1

    def process(
        self,
        image: Any,
        *,
        image_width: int,
        image_height: int,
        frame_seq: int,
        capture_monotonic_ns: int,
    ) -> FrameDetections:
        event, _candidates = self._process_event(
            image,
            image_width=image_width,
            image_height=image_height,
            frame_seq=frame_seq,
            capture_monotonic_ns=capture_monotonic_ns,
        )
        return event

    def process_with_obstacle_footprints(
        self,
        image: Any,
        *,
        image_width: int,
        image_height: int,
        frame_seq: int,
        capture_monotonic_ns: int,
        projector: CalibratedObstacleFootprintProjector,
        static_classes: set[str] | frozenset[str],
        dynamic_classes: set[str] | frozenset[str],
    ) -> tuple[FrameDetections, ObstacleFootprintFrame, dict[str, int]]:
        """Infer once, then bind the same raw polygons to tracked detections."""
        event, candidates = self._process_event(
            image,
            image_width=image_width,
            image_height=image_height,
            frame_seq=frame_seq,
            capture_monotonic_ns=capture_monotonic_ns,
        )
        footprints, rejected = projector.project_frame(
            event,
            candidates,
            static_classes=static_classes,
            dynamic_classes=dynamic_classes,
        )
        return event, footprints, rejected

    def _process_event(
        self,
        image: Any,
        *,
        image_width: int,
        image_height: int,
        frame_seq: int,
        capture_monotonic_ns: int,
    ) -> tuple[FrameDetections, tuple[CandidateDetection, ...]]:
        if frame_seq <= self._last_frame_seq:
            raise ValueError("frame_seq must increase monotonically")
        if capture_monotonic_ns < self._last_capture_ns:
            raise ValueError("capture_monotonic_ns must not move backwards")
        started = time.perf_counter_ns()
        raw_candidates, backend_timing = self.backend.predict(image)
        candidates = tuple(raw_candidates)
        before_tracking = time.perf_counter_ns()
        positions = [
            self.localizer.locate(
                item,
                image_width=image_width,
                image_height=image_height,
                capture_monotonic_ns=capture_monotonic_ns,
            )
            for item in candidates
        ]
        detections = self.tracker.update(
            candidates,
            image_width=image_width,
            image_height=image_height,
            positions=positions,
        )
        completed = time.perf_counter_ns()
        preprocess = float(backend_timing.get("preprocess", 0.0))
        inference = float(backend_timing.get("inference", 0.0))
        postprocess = float(backend_timing.get("postprocess", 0.0))
        tracking = (completed - before_tracking) / 1_000_000.0
        measured_total = (completed - started) / 1_000_000.0
        total = max(measured_total, preprocess + inference + postprocess + tracking)
        event = FrameDetections(
            source=self.source,
            frame_id=self.frame_id,
            frame_seq=frame_seq,
            capture_monotonic_ns=capture_monotonic_ns,
            publish_monotonic_ns=time.monotonic_ns(),
            image=ImageInfo(image_width, image_height),
            model=self.backend.model_info,
            detections=detections,
            timing_ms=Timing(preprocess, inference, postprocess, tracking, total),
        )
        event.validate(self.allowed_classes)
        self._last_frame_seq = frame_seq
        self._last_capture_ns = capture_monotonic_ns
        return event, candidates
