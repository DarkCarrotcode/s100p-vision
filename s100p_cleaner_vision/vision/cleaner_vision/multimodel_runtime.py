from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any, Callable, Mapping

from .compute_scheduler import AdaptiveComputeScheduler, ScheduledFrame
from .fusion import SurfaceContactEvidence, fuse_candidate_evidence
from .map_bridge import VisionMapBridge
from .obstacle_footprint import CalibratedObstacleFootprintProjector
from .pipeline import VisionPipeline
from .protocol import FrameDetections, ModelInfo


@dataclass(frozen=True)
class MultiModelRuntimeConfig:
    candidate_memory_ms: float = 500.0
    surface_contact_samples: int = 9
    leaf_surface_samples: int = 257
    leaf_surface_context_ring_fraction: float = 0.10
    leaf_surface_context_ring_min_px: int = 6
    leaf_surface_context_ring_max_px: int = 48
    minimum_leaf_traversable_probability: float = 0.80
    minimum_leaf_valid_contact_fraction: float = 0.80

    def validate(self) -> None:
        if not math.isfinite(self.candidate_memory_ms) or self.candidate_memory_ms <= 0:
            raise ValueError("candidate memory must be positive and finite")
        if self.surface_contact_samples < 3 or self.surface_contact_samples > 65:
            raise ValueError("surface contact samples must be in [3, 65]")
        if self.leaf_surface_samples < 16 or self.leaf_surface_samples > 4096:
            raise ValueError("leaf surface samples must be in [16, 4096]")
        if (
            not math.isfinite(self.leaf_surface_context_ring_fraction)
            or not 0.01 <= self.leaf_surface_context_ring_fraction <= 0.50
        ):
            raise ValueError("leaf surface context ring fraction must be in [0.01, 0.50]")
        if (
            self.leaf_surface_context_ring_min_px < 1
            or self.leaf_surface_context_ring_max_px < self.leaf_surface_context_ring_min_px
        ):
            raise ValueError("leaf surface context ring pixel bounds are invalid")
        for value in (
            self.minimum_leaf_traversable_probability,
            self.minimum_leaf_valid_contact_fraction,
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("leaf surface gate thresholds must be in [0, 1]")


def surface_evidence_for_search(
    search_event: FrameDetections,
    probability: Any,
    surface_model: ModelInfo,
    *,
    sample_count: int = 9,
    pixel_valid: Callable[[float, float], bool] | None = None,
) -> tuple[SurfaceContactEvidence, ...]:
    search_event.validate()
    surface_model.validate()
    if not surface_model.sha256:
        raise ValueError("surface model SHA-256 is required")
    if sample_count < 3:
        raise ValueError("surface sample_count must be at least three")
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError("NumPy is required for surface evidence sampling") from error
    values = np.asarray(probability)
    expected = (search_event.image.height, search_event.image.width)
    if values.shape != expected or not np.all(np.isfinite(values)):
        raise ValueError(f"surface probability must be finite with shape {expected}")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise ValueError("surface probability must lie in [0, 1]")
    valid = pixel_valid or (lambda _u, _v: True)
    result = []
    for detection in search_event.detections:
        x1, _y1, x2, y2 = detection.bbox_xyxy_px
        points = [
            (x1 + (x2 - x1) * index / (sample_count - 1), min(y2, expected[0] - 1))
            for index in range(sample_count)
        ]
        accepted = [(u, v) for u, v in points if valid(u, v)]
        samples = [
            float(values[
                min(expected[0] - 1, max(0, int(round(v)))),
                min(expected[1] - 1, max(0, int(round(u)))),
            ])
            for u, v in accepted
        ]
        result.append(SurfaceContactEvidence(
            target_id=detection.track_id,
            source=search_event.source,
            frame_seq=search_event.frame_seq,
            capture_monotonic_ns=search_event.capture_monotonic_ns,
            model_sha256=surface_model.sha256,
            traversable_probability=(sum(samples) / len(samples) if samples else 0.0),
            valid_contact_fraction=len(accepted) / len(points),
        ))
    return tuple(result)


def surface_evidence_for_leaf_polygons(
    leaf_event: FrameDetections,
    probability: Any,
    surface_model: ModelInfo,
    *,
    sample_count: int = 257,
    context_ring_fraction: float = 0.10,
    context_ring_min_px: int = 6,
    context_ring_max_px: int = 48,
    pixel_valid: Callable[[float, float], bool] | None = None,
) -> tuple[SurfaceContactEvidence, ...]:
    """Infer support surface from an immediate ring outside each leaf polygon.

    Dense leaves occlude the road they lie on. Sampling inside the polygon
    therefore contradicts a surface model trained to classify visible road
    pixels. The outside context ring estimates whether the patch is surrounded
    by sweepable surface while retaining fail-closed valid-pixel accounting.
    """
    leaf_event.validate()
    surface_model.validate()
    if not surface_model.sha256:
        raise ValueError("surface model SHA-256 is required")
    if sample_count < 16:
        raise ValueError("leaf polygon sample_count must be at least 16")
    if not math.isfinite(context_ring_fraction) or not 0.01 <= context_ring_fraction <= 0.50:
        raise ValueError("leaf context ring fraction must be in [0.01, 0.50]")
    if context_ring_min_px < 1 or context_ring_max_px < context_ring_min_px:
        raise ValueError("leaf context ring pixel bounds are invalid")
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise RuntimeError("OpenCV and NumPy are required for leaf surface sampling") from error
    values = np.asarray(probability)
    expected = (leaf_event.image.height, leaf_event.image.width)
    if values.shape != expected or not np.all(np.isfinite(values)):
        raise ValueError(f"surface probability must be finite with shape {expected}")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise ValueError("surface probability must lie in [0, 1]")
    valid = pixel_valid or (lambda _u, _v: True)
    output: list[SurfaceContactEvidence] = []
    for detection in leaf_event.detections:
        if len(detection.polygon_xy_px) < 3:
            # A bbox does not identify which pixels are leaf and which pixels
            # are visible support context.  Falling back to the bbox bottom
            # edge can therefore promote an unverified leaf patch into the
            # map.  Keep the annotation, but fail the surface gate closed.
            output.append(SurfaceContactEvidence(
                target_id=detection.track_id,
                source=leaf_event.source,
                frame_seq=leaf_event.frame_seq,
                capture_monotonic_ns=leaf_event.capture_monotonic_ns,
                model_sha256=surface_model.sha256,
                traversable_probability=0.0,
                valid_contact_fraction=0.0,
            ))
            continue
        x1, y1, x2, y2 = detection.bbox_xyxy_px
        shorter_extent = max(1.0, min(x2 - x1, y2 - y1))
        radius = max(
            context_ring_min_px,
            min(context_ring_max_px, int(round(shorter_extent * context_ring_fraction))),
        )
        # Deliberately retain the portion of the context ring that falls
        # outside the image.  Those samples count as invalid, so a leaf patch
        # clipped by an image edge cannot appear to have complete visible
        # support merely because the unobserved part was cropped away.
        left = int(math.floor(x1)) - radius
        top = int(math.floor(y1)) - radius
        right = int(math.ceil(x2)) + radius + 1
        bottom = int(math.ceil(y2)) + radius + 1
        mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
        polygon = np.asarray([
            (int(round(u - left)), int(round(v - top)))
            for u, v in detection.polygon_xy_px
        ], dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 1)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        dilated = cv2.dilate(mask, kernel, iterations=1)
        ring = (dilated > 0) & (mask == 0)
        rows, columns = np.nonzero(ring)
        total = len(rows)
        if total == 0:
            sampled: list[tuple[int, int]] = []
        elif total <= sample_count:
            sampled = list(zip(rows.tolist(), columns.tolist()))
        else:
            indices = np.linspace(0, total - 1, sample_count, dtype=np.int64)
            sampled = [(int(rows[index]), int(columns[index])) for index in indices]
        accepted = []
        for row, column in sampled:
            image_row = row + top
            image_column = column + left
            if not (0 <= image_row < expected[0] and 0 <= image_column < expected[1]):
                continue
            if valid(float(image_column), float(image_row)):
                accepted.append((image_row, image_column))
        samples = [float(values[row, column]) for row, column in accepted]
        output.append(SurfaceContactEvidence(
            target_id=detection.track_id,
            source=leaf_event.source,
            frame_seq=leaf_event.frame_seq,
            capture_monotonic_ns=leaf_event.capture_monotonic_ns,
            model_sha256=surface_model.sha256,
            traversable_probability=(sum(samples) / len(samples) if samples else 0.0),
            valid_contact_fraction=(len(accepted) / len(sampled) if sampled else 0.0),
        ))
    return tuple(output)


class MultiModelCycleRunner:
    """One capture-frame compute/fusion/map transaction.

    This class deliberately has no MCU publisher. Returned reports and all
    nested products keep motion authorization false.
    """

    def __init__(
        self,
        *,
        search_pipeline: VisionPipeline,
        obstacle_pipeline: VisionPipeline,
        refine_pipeline: VisionPipeline | None = None,
        leaf_pipeline: VisionPipeline | None = None,
        surface_backend: Any | None = None,
        obstacle_projector: CalibratedObstacleFootprintProjector | None = None,
        map_bridge: VisionMapBridge | None = None,
        scheduler: AdaptiveComputeScheduler | None = None,
        search_classes: Mapping[int, str] | None = None,
        obstacle_classes: Mapping[int, str] | None = None,
        refine_classes: Mapping[int, str] | None = None,
        leaf_classes: Mapping[int, str] | None = None,
        static_classes: frozenset[str] = frozenset({"static_obstacle"}),
        dynamic_classes: frozenset[str] = frozenset({"dynamic_obstacle"}),
        config: MultiModelRuntimeConfig | None = None,
    ) -> None:
        self.config = config or MultiModelRuntimeConfig()
        self.config.validate()
        self.search_pipeline = search_pipeline
        self.obstacle_pipeline = obstacle_pipeline
        self.refine_pipeline = refine_pipeline
        self.leaf_pipeline = leaf_pipeline
        self.surface_backend = surface_backend
        self.obstacle_projector = obstacle_projector
        self.map_bridge = map_bridge
        self.scheduler = scheduler or AdaptiveComputeScheduler()
        self.search_classes = dict(search_classes or search_pipeline.allowed_classes or {})
        self.obstacle_classes = dict(obstacle_classes or obstacle_pipeline.allowed_classes or {})
        self.refine_classes = dict(
            refine_classes or (refine_pipeline.allowed_classes if refine_pipeline else {}) or {}
        )
        self.leaf_classes = dict(
            leaf_classes or (leaf_pipeline.allowed_classes if leaf_pipeline else {}) or {}
        )
        self.static_classes = static_classes
        self.dynamic_classes = dynamic_classes
        if static_classes & dynamic_classes:
            raise ValueError("static and dynamic class sets must be disjoint")
        if self.refine_pipeline is None and self.scheduler.config.nominal_fps[2] > 0:
            raise ValueError("scheduler enables refine but no refine pipeline was supplied")
        if self.leaf_pipeline is None and self.scheduler.config.nominal_fps[3] > 0:
            raise ValueError("scheduler enables leaf but no leaf pipeline was supplied")
        if self.surface_backend is None and self.scheduler.config.nominal_fps[4] > 0:
            raise ValueError("scheduler enables surface but no surface backend was supplied")
        for component in (obstacle_pipeline, refine_pipeline, leaf_pipeline):
            if component is not None and (
                component.source != search_pipeline.source
                or component.frame_id != search_pipeline.frame_id
            ):
                raise ValueError("all model pipelines must share source and frame_id")
        self._last_candidate_capture_ns: int | None = None

    def _candidate_present(self, capture_ns: int) -> bool:
        if self._last_candidate_capture_ns is None:
            return False
        age_ms = (capture_ns - self._last_candidate_capture_ns) / 1_000_000.0
        return 0.0 <= age_ms <= self.config.candidate_memory_ms

    def process(
        self,
        image: Any,
        *,
        image_width: int,
        image_height: int,
        frame_seq: int,
        capture_monotonic_ns: int,
        vehicle_speed_mps: float | None = None,
        speed_sample_monotonic_ns: int | None = None,
    ) -> dict[str, Any]:
        self.scheduler.submit(ScheduledFrame(
            frame_seq,
            capture_monotonic_ns,
            image,
            vehicle_speed_mps=vehicle_speed_mps,
            speed_sample_monotonic_ns=speed_sample_monotonic_ns,
        ))
        decision = self.scheduler.schedule(
            max(time.monotonic_ns(), capture_monotonic_ns),
            candidate_present=self._candidate_present(capture_monotonic_ns),
        )
        if decision.frame is None:
            return {
                "schema": "cleaner.vision-multimodel-cycle/1.0",
                "frame_seq": frame_seq,
                "capture_monotonic_ns": capture_monotonic_ns,
                "roles": [],
                "stale_frame_dropped": decision.stale_frame_dropped,
                "speed_policy": {
                    "vehicle_speed_mps": decision.vehicle_speed_mps,
                    "speed_sample_age_ms": decision.speed_sample_age_ms,
                    "speed_sample_stale": decision.speed_sample_stale,
                    "optional_models_suppressed_for_speed": (
                        decision.optional_models_suppressed_for_speed
                    ),
                    "required_obstacle_fps": decision.required_obstacle_fps,
                    "obstacle_rate_speed_assumption_mps": (
                        decision.obstacle_rate_speed_assumption_mps
                    ),
                    "obstacle_distance_since_last_sample_m": (
                        decision.obstacle_distance_since_last_sample_m
                    ),
                    "obstacle_spatial_sampling_met": (
                        decision.obstacle_spatial_sampling_met
                    ),
                },
                "scheduler": self.scheduler.report(),
                "motion_authorized": False,
            }
        started = time.perf_counter_ns()
        search_event = obstacle_event = refine_event = leaf_event = None
        footprints = None
        footprint_rejected: dict[str, int] = {}
        surface_probability = None
        surface_timing = None
        success = False
        try:
            for role in decision.roles:
                if role == "obstacle":
                    if self.obstacle_projector is None:
                        obstacle_event = self.obstacle_pipeline.process(
                            image, image_width=image_width, image_height=image_height,
                            frame_seq=frame_seq, capture_monotonic_ns=capture_monotonic_ns,
                        )
                    else:
                        obstacle_event, footprints, footprint_rejected = (
                            self.obstacle_pipeline.process_with_obstacle_footprints(
                                image, image_width=image_width, image_height=image_height,
                                frame_seq=frame_seq,
                                capture_monotonic_ns=capture_monotonic_ns,
                                projector=self.obstacle_projector,
                                static_classes=set(self.static_classes),
                                dynamic_classes=set(self.dynamic_classes),
                            )
                        )
                elif role == "search":
                    search_event = self.search_pipeline.process(
                        image, image_width=image_width, image_height=image_height,
                        frame_seq=frame_seq, capture_monotonic_ns=capture_monotonic_ns,
                    )
                elif role == "refine":
                    refine_event = self.refine_pipeline.process(
                        image, image_width=image_width, image_height=image_height,
                        frame_seq=frame_seq, capture_monotonic_ns=capture_monotonic_ns,
                    )
                elif role == "leaf":
                    leaf_event = self.leaf_pipeline.process(
                        image, image_width=image_width, image_height=image_height,
                        frame_seq=frame_seq, capture_monotonic_ns=capture_monotonic_ns,
                    )
                elif role == "surface":
                    surface_probability, surface_timing = self.surface_backend.predict(image)
                else:
                    raise RuntimeError(f"unsupported scheduled role: {role}")
            surface_evidence = ()
            leaf_surface_evidence = ()
            leaf_map_event = leaf_event
            leaf_surface_gate = None
            if surface_probability is not None:
                if search_event is None and leaf_event is None:
                    raise RuntimeError("SURFACE was scheduled without same-frame SEARCH or LEAF")
                pixel_valid = None
                if self.obstacle_projector is not None:
                    camera = self.obstacle_projector.calibration.camera
                    if (camera.width, camera.height) != (image_width, image_height):
                        raise ValueError("surface evidence camera resolution mismatch")
                    pixel_valid = lambda u, v: not camera.is_pixel_excluded(u, v)
                if search_event is not None:
                    surface_evidence = surface_evidence_for_search(
                        search_event, surface_probability,
                        self.surface_backend.model_info,
                        sample_count=self.config.surface_contact_samples,
                        pixel_valid=pixel_valid,
                    )
                if leaf_event is not None:
                    leaf_surface_evidence = surface_evidence_for_leaf_polygons(
                        leaf_event, surface_probability,
                        self.surface_backend.model_info,
                        sample_count=self.config.leaf_surface_samples,
                        context_ring_fraction=self.config.leaf_surface_context_ring_fraction,
                        context_ring_min_px=self.config.leaf_surface_context_ring_min_px,
                        context_ring_max_px=self.config.leaf_surface_context_ring_max_px,
                        pixel_valid=pixel_valid,
                    )
                    accepted_ids = {
                        item.target_id for item in leaf_surface_evidence
                        if (
                            item.traversable_probability
                            >= self.config.minimum_leaf_traversable_probability
                            and item.valid_contact_fraction
                            >= self.config.minimum_leaf_valid_contact_fraction
                        )
                    }
                    leaf_map_event = replace(
                        leaf_event,
                        detections=tuple(
                            item for item in leaf_event.detections
                            if item.track_id in accepted_ids
                        ),
                    )
                    leaf_surface_gate = {
                        "schema": "cleaner.vision-leaf-surface-gate/1.0",
                        "sampling_method": "outside_polygon_context_ring",
                        "support_semantics": "sweepable_hardscape_context",
                        "samples_per_polygon": self.config.leaf_surface_samples,
                        "context_ring_fraction": self.config.leaf_surface_context_ring_fraction,
                        "context_ring_min_px": self.config.leaf_surface_context_ring_min_px,
                        "context_ring_max_px": self.config.leaf_surface_context_ring_max_px,
                        "evaluated": len(leaf_event.detections),
                        "accepted": len(leaf_map_event.detections),
                        "rejected": len(leaf_event.detections) - len(leaf_map_event.detections),
                        "minimum_traversable_probability": self.config.minimum_leaf_traversable_probability,
                        "minimum_valid_contact_fraction": self.config.minimum_leaf_valid_contact_fraction,
                        "surface_model_sha256": self.surface_backend.model_info.sha256,
                        "evidence": [item.__dict__ for item in leaf_surface_evidence],
                        "motion_authorized": False,
                    }
            elif leaf_event is not None:
                raise RuntimeError("LEAF was scheduled without mandatory same-frame SURFACE")
            fusion = None
            if search_event is not None and (refine_event is not None or surface_evidence):
                fusion = fuse_candidate_evidence(
                    search_event,
                    refine=refine_event,
                    surface=surface_evidence,
                    now_monotonic_ns=max(time.monotonic_ns(), search_event.publish_monotonic_ns),
                )
            map_report = None
            if self.map_bridge is not None:
                now_ns = time.monotonic_ns()
                publications = [
                    event.publish_monotonic_ns
                    for event in (search_event, leaf_event, obstacle_event) if event is not None
                ]
                now_ns = max([now_ns, *publications])
                map_events = [
                    event for event in (search_event, leaf_map_event, obstacle_event)
                    if event is not None
                ]
                if len(map_events) >= 2:
                    map_report = self.map_bridge.ingest_multimodel(
                        search_event=search_event,
                        obstacle_event=obstacle_event,
                        leaf_event=leaf_map_event,
                        now_monotonic_ns=now_ns,
                        search_allowed_classes=self.search_classes or None,
                        obstacle_allowed_classes=self.obstacle_classes or None,
                        leaf_allowed_classes=self.leaf_classes or None,
                        obstacle_footprints=footprints,
                    )
                elif search_event is not None:
                    map_report = self.map_bridge.ingest(
                        search_event, now_monotonic_ns=now_ns,
                        allowed_classes=self.search_classes or None,
                    )
                elif obstacle_event is not None:
                    map_report = self.map_bridge.ingest(
                        obstacle_event, now_monotonic_ns=now_ns,
                        allowed_classes=self.obstacle_classes or None,
                        obstacle_footprints=footprints,
                    )
                elif leaf_map_event is not None:
                    map_report = self.map_bridge.ingest(
                        leaf_map_event,
                        now_monotonic_ns=max(now_ns, leaf_map_event.publish_monotonic_ns),
                        allowed_classes=self.leaf_classes or None,
                    )
            if search_event is not None:
                self._last_candidate_capture_ns = (
                    capture_monotonic_ns if search_event.detections else None
                )
            success = True
        finally:
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            self.scheduler.observe_cycle(elapsed_ms, success=success)
        return {
            "schema": "cleaner.vision-multimodel-cycle/1.0",
            "frame_seq": frame_seq,
            "capture_monotonic_ns": capture_monotonic_ns,
            "roles": list(decision.roles),
            "cycle_elapsed_ms": elapsed_ms,
            "speed_policy": {
                "vehicle_speed_mps": decision.vehicle_speed_mps,
                "speed_sample_age_ms": decision.speed_sample_age_ms,
                "speed_sample_stale": decision.speed_sample_stale,
                "optional_models_suppressed_for_speed": (
                    decision.optional_models_suppressed_for_speed
                ),
                "required_obstacle_fps": decision.required_obstacle_fps,
                "obstacle_rate_speed_assumption_mps": (
                    decision.obstacle_rate_speed_assumption_mps
                ),
                "obstacle_distance_since_last_sample_m": (
                    decision.obstacle_distance_since_last_sample_m
                ),
                "obstacle_spatial_sampling_met": (
                    decision.obstacle_spatial_sampling_met
                ),
            },
            "events": {
                "search": search_event.to_dict(self.search_classes or None) if search_event else None,
                "obstacle": obstacle_event.to_dict(self.obstacle_classes or None) if obstacle_event else None,
                "refine": refine_event.to_dict(self.refine_classes or None) if refine_event else None,
                "leaf": leaf_event.to_dict(self.leaf_classes or None) if leaf_event else None,
            },
            "surface_timing_ms": surface_timing,
            "leaf_surface_gate": leaf_surface_gate,
            "fusion": fusion,
            "obstacle_footprint_rejected": footprint_rejected,
            "map": map_report,
            "scheduler": self.scheduler.report(),
            "motion_authorized": False,
        }
