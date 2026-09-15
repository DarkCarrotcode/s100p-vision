from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamic_tracking import DynamicObservation, DynamicObstacleTracker
from .geometry import CameraModel, GroundPlane, Pose2D
from .mapping import SemanticOccupancyGrid
from .surface_gate import evaluate_litter_surface_support
from .types import Detection


DEFAULT_LITTER_CLASSES = {"litter", "leaf", "plastic", "paper", "metal_glass", "organic", "bulky_other"}
DEFAULT_CANDIDATE_LITTER_CLASSES = {
    "candidate_litter", "candidate_plastic", "candidate_face_mask", "candidate_pile",
}
DEFAULT_DYNAMIC_CLASSES = {
    "dynamic_obstacle", "person", "bicycle", "motorcycle", "car", "bus", "truck", "animal"
}
DEFAULT_STATIC_CLASSES = {
    "static_obstacle", "curb", "bollard", "barrier", "tree", "pole", "wall", "cone", "bin",
    # Conservative COCO classes that may occupy a road or pavement. They are
    # projected by their box bottom and remain obstacles even if semantically
    # unusual for a sanitation route.
    "bench", "fire_hydrant", "stop_sign", "parking_meter", "chair", "couch",
    "potted_plant", "dining_table", "suitcase",
}


@dataclass
class PerceptionPipeline:
    camera: CameraModel
    grid: SemanticOccupancyGrid
    litter_classes: set[str] = field(default_factory=lambda: set(DEFAULT_LITTER_CLASSES))
    candidate_litter_classes: set[str] = field(
        default_factory=lambda: set(DEFAULT_CANDIDATE_LITTER_CLASSES)
    )
    dynamic_classes: set[str] = field(default_factory=lambda: set(DEFAULT_DYNAMIC_CLASSES))
    static_classes: set[str] = field(default_factory=lambda: set(DEFAULT_STATIC_CLASSES))
    ground_surface_classes: set[str] = field(default_factory=lambda: {"leaf"})
    min_score: float = 0.35
    class_thresholds: dict[str, float] = field(default_factory=dict)
    dynamic_tracker: DynamicObstacleTracker | None = None
    require_traversable_mask: bool = False
    minimum_litter_traversable_fraction: float = 0.80
    last_dynamic_tracker_update: dict | None = field(default=None, init=False)
    last_surface_rejections: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_litter_traversable_fraction <= 1.0:
            raise ValueError("minimum litter traversable fraction must be in [0, 1]")

    def _ground_visibility_mask(
        self, pose: Pose2D, ground_plane: GroundPlane
    ):
        """Approximate the currently visible ground wedge in map cells."""
        try:
            horizon = self.camera.ground_horizon_y(ground_plane)
        except ValueError:
            return self.grid.world_polygon_mask([])
        top_v = max(0.0, min(float(self.camera.height - 1), horizon + 1.0))
        bottom_v = float(self.camera.height - 1)
        sample_count = 64
        rows = [
            bottom_v - (bottom_v - top_v) * index / (sample_count - 1)
            for index in range(sample_count)
        ]
        left_vehicle = []
        right_vehicle = []
        for v in rows:
            left = self.camera.pixel_to_vehicle_ground(0.0, v, ground_plane)
            right = self.camera.pixel_to_vehicle_ground(
                float(self.camera.width - 1), v, ground_plane
            )
            if left is not None:
                left_vehicle.append(left)
            if right is not None:
                right_vehicle.append(right)
        polygon_vehicle = [*left_vehicle, *reversed(right_vehicle)]
        visible = self.grid.world_polygon_mask(
            pose.vehicle_to_map(point) for point in polygon_vehicle
        )
        for polygon in getattr(self.camera, "excluded_image_polygons", ()):
            excluded_vehicle = self.camera.pixels_to_vehicle_ground(polygon, ground_plane)
            if len(excluded_vehicle) >= 3:
                visible &= ~self.grid.world_polygon_mask(
                    pose.vehicle_to_map(point) for point in excluded_vehicle
                )
        return visible

    def process(
        self,
        detections: list[Detection],
        pose: Pose2D | None = None,
        *,
        elapsed_s: float | None = None,
        ground_plane: GroundPlane | None = None,
        timestamp_s: float | None = None,
        traversable_image_mask: np.ndarray | None = None,
    ) -> list[dict]:
        pose = pose or Pose2D()
        visible_ground = None
        if timestamp_s is not None:
            self.grid.prune_unconfirmed_litter(timestamp_s)
            self.grid.prune_candidate_litter(timestamp_s)
            visible_ground = self._ground_visibility_mask(
                pose, ground_plane or GroundPlane()
            )
        occlusion_shadow = None
        self.grid.decay_dynamic(elapsed_s)
        projected_results = []
        self.last_surface_rejections = []
        dynamic_observations: list[DynamicObservation] = []
        for detection in detections:
            threshold = self.class_thresholds.get(detection.label, self.min_score)
            if detection.score < threshold:
                continue
            surface_gate = None
            if detection.label in self.litter_classes | self.candidate_litter_classes:
                if traversable_image_mask is not None:
                    surface_gate = evaluate_litter_surface_support(
                        detection,
                        traversable_image_mask,
                        self.camera,
                        ground_surface_classes=self.ground_surface_classes,
                        minimum_fraction=self.minimum_litter_traversable_fraction,
                    ).to_dict()
                elif self.require_traversable_mask:
                    surface_gate = {
                        "method": "missing_required_mask",
                        "sample_count": 0,
                        "traversable_count": 0,
                        "fraction": 0.0,
                        "minimum_fraction": self.minimum_litter_traversable_fraction,
                        "passed": False,
                    }
                # Candidate-only detections remain harmless and retain surface
                # diagnostics for later human promotion. Qualified litter must
                # pass before it can mutate the sweepable map layer.
                if (
                    detection.label in self.litter_classes
                    and surface_gate is not None
                    and not surface_gate["passed"]
                ):
                    self.last_surface_rejections.append(
                        {
                            **detection.to_dict(),
                            "reason": "outside_traversable_surface",
                            "surface_gate": surface_gate,
                        }
                    )
                    continue
            raw_pixels = detection.contact_band_pixels()
            filter_excluded = getattr(self.camera, "filter_excluded_pixels", None)
            pixels = (
                filter_excluded(raw_pixels)
                if filter_excluded is not None
                else raw_pixels
            )
            footprint_vehicle_points: list[tuple[float, float]] = []
            if detection.label in self.ground_surface_classes and len(detection.polygon) >= 3:
                stride = max(1, len(detection.polygon) // 128)
                sampled_footprint = detection.polygon[::stride]
                # A partially hidden ground mask must not be closed across an
                # excluded hood/dashboard region. Fall back to its visible
                # contact band instead of inventing a filled polygon.
                is_excluded = getattr(self.camera, "is_pixel_excluded", lambda _u, _v: False)
                if all(not is_excluded(*point) for point in sampled_footprint):
                    footprint_vehicle_points = self.camera.pixels_to_vehicle_ground(
                        sampled_footprint, ground_plane
                    )
            vehicle_points = self.camera.pixels_to_vehicle_ground(pixels, ground_plane)
            if not vehicle_points:
                continue
            map_points = [pose.vehicle_to_map(point) for point in vehicle_points]
            footprint_map_points = [
                pose.vehicle_to_map(point) for point in footprint_vehicle_points
            ]
            detection_shadow_cells = None
            if detection.label in self.candidate_litter_classes:
                if timestamp_s is None:
                    raise ValueError("timestamp_s is required for candidate litter mapping")
                kind = "candidate_litter"
                # Candidate geometry is not yet trusted to lie on a traversable
                # plane, so record only its projected contact band.  Polygon
                # filling is reserved for promoted sweepable-ground litter.
                self.grid.update_candidate_litter(
                    map_points,
                    label=detection.label,
                    score=detection.score,
                    timestamp_s=timestamp_s,
                )
            elif detection.label in self.litter_classes:
                kind = "litter"
                if len(footprint_vehicle_points) >= 3:
                    self.grid.update_litter_polygon(
                        footprint_map_points,
                        label=detection.label,
                        score=detection.score,
                        timestamp_s=timestamp_s,
                    )
                else:
                    self.grid.update_from_vehicle_points(
                        pose,
                        vehicle_points,
                        kind=kind,
                        label=detection.label,
                        score=detection.score,
                        timestamp_s=timestamp_s,
                    )
            elif detection.dynamic or detection.label in self.dynamic_classes:
                kind = "dynamic"
                self.grid.update_from_vehicle_points(
                    pose,
                    vehicle_points,
                    kind="obstacle",
                    label=detection.label,
                    score=detection.score,
                    dynamic=True,
                    timestamp_s=timestamp_s,
                )
                dynamic_observations.append(DynamicObservation(
                    label=detection.label,
                    x_m=sum(point[0] for point in map_points) / len(map_points),
                    y_m=sum(point[1] for point in map_points) / len(map_points),
                    score=detection.score,
                    external_track_id=detection.track_id,
                ))
            elif detection.label in self.static_classes:
                kind = "static"
                self.grid.update_from_vehicle_points(
                    pose,
                    vehicle_points,
                    kind="obstacle",
                    label=detection.label,
                    score=detection.score,
                    dynamic=False,
                    timestamp_s=timestamp_s,
                )
            else:
                continue
            if kind in {"static", "dynamic"} and visible_ground is not None:
                detection_shadow = self.grid.obstacle_occlusion_shadow(
                    (pose.x_m, pose.y_m), map_points
                )
                detection_shadow_cells = int(detection_shadow.sum())
                occlusion_shadow = (
                    detection_shadow
                    if occlusion_shadow is None
                    else occlusion_shadow | detection_shadow
                )
            projected_results.append(
                {
                    **detection.to_dict(),
                    "map_kind": kind,
                    "contact_geometry": (
                        "polygon_lower_envelope"
                        if len(detection.polygon) >= 3
                        else "bbox_bottom_three_point"
                    ),
                    "contact_pixel_count": len(pixels),
                    "contact_input_pixel_count": len(raw_pixels),
                    "contact_excluded_pixel_count": len(raw_pixels) - len(pixels),
                    "contact_projected_count": len(vehicle_points),
                    "contact_vehicle_xy_m": [list(p) for p in vehicle_points],
                    "contact_map_xy_m": [list(point) for point in map_points],
                    "footprint_map_xy_m": [list(point) for point in footprint_map_points],
                    "occlusion_shadow_cells": detection_shadow_cells,
                    "ground_plane": (ground_plane or GroundPlane()).to_dict(),
                    "surface_gate": surface_gate,
                }
            )
        if timestamp_s is not None and visible_ground is not None:
            if occlusion_shadow is not None:
                visible_ground = visible_ground & ~occlusion_shadow
            self.grid.prune_unconfirmed_static(timestamp_s, visible_ground)
        self.last_dynamic_tracker_update = None
        if self.dynamic_tracker is not None:
            if timestamp_s is None:
                raise ValueError("timestamp_s is required when dynamic prediction is enabled")
            tracker_update = self.dynamic_tracker.update(timestamp_s, dynamic_observations)
            self.grid.clear_dynamic_predictions()
            for prediction in tracker_update.predictions:
                self.grid.update_dynamic_prediction(
                    (
                        (point.x_m, point.y_m, point.radius_m, point.confidence)
                        for point in prediction.points
                    ),
                    track_id=prediction.track_id,
                    label=prediction.label,
                    velocity_xy_mps=prediction.velocity_xy_mps,
                )
            self.last_dynamic_tracker_update = tracker_update.to_dict()
        return projected_results
