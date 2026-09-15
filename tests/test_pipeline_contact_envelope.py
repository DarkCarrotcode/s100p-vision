from __future__ import annotations

import numpy as np

from sanitation_vision.geometry import GroundPlane, Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.pipeline import PerceptionPipeline
from sanitation_vision.types import Detection


class _EnvelopeProjectionCamera:
    width = 320
    height = 240

    @staticmethod
    def pixels_to_vehicle_ground(points, ground_plane=None):
        # Preserve x ordering and turn lower pixels into nearer ground range.
        return [
            (12.0 - float(v) / 30.0, (160.0 - float(u)) / 40.0)
            for u, v in points
        ]


class _ExcludedProjectionCamera(_EnvelopeProjectionCamera):
    excluded_image_polygons = (
        ((0.0, 180.0), (320.0, 180.0), (320.0, 240.0), (0.0, 240.0)),
    )

    @staticmethod
    def is_pixel_excluded(u, v):
        return float(v) >= 180.0

    @classmethod
    def filter_excluded_pixels(cls, points):
        return [point for point in points if not cls.is_pixel_excluded(*point)]


def test_obstacle_polygon_lower_envelope_reaches_map_as_multiple_contacts() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=14.0,
        height_m=10.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-5.0,
    ))
    pipeline = PerceptionPipeline(_EnvelopeProjectionCamera(), grid)
    pipeline._ground_visibility_mask = lambda pose, plane: np.ones(  # type: ignore[method-assign]
        (grid.rows, grid.cols), dtype=bool
    )
    detection = Detection(
        "static_obstacle",
        0.95,
        (80.0, 80.0, 240.0, 220.0),
        (
            (80.0, 80.0), (240.0, 80.0),
            (240.0, 180.0), (200.0, 210.0),
            (160.0, 190.0), (120.0, 220.0), (80.0, 180.0),
        ),
    )
    accepted = pipeline.process(
        [detection],
        Pose2D(),
        elapsed_s=0.0,
        ground_plane=GroundPlane(),
        timestamp_s=0.0,
    )
    contacts = accepted[0]["contact_map_xy_m"]
    self_x = [point[0] for point in contacts]
    self_y = [point[1] for point in contacts]
    assert len(contacts) > 3
    assert accepted[0]["contact_geometry"] == "polygon_lower_envelope"
    assert accepted[0]["contact_pixel_count"] == len(contacts)
    assert accepted[0]["contact_projected_count"] == len(contacts)
    assert max(self_x) - min(self_x) > 1.0
    assert max(self_y) - min(self_y) > 3.0
    assert accepted[0]["occlusion_shadow_cells"] > 0
    assert int(np.count_nonzero(grid.static_hits)) > len(contacts) * 9


def test_fully_excluded_self_vehicle_detection_never_reaches_map() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=14.0, height_m=10.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-5.0,
    ))
    pipeline = PerceptionPipeline(_ExcludedProjectionCamera(), grid)
    pipeline._ground_visibility_mask = lambda pose, plane: np.ones(  # type: ignore[method-assign]
        (grid.rows, grid.cols), dtype=bool
    )
    accepted = pipeline.process(
        [Detection("dynamic_obstacle", 0.9, (20.0, 190.0, 300.0, 235.0))],
        Pose2D(), elapsed_s=0.0, ground_plane=GroundPlane(), timestamp_s=0.0,
    )
    assert accepted == []
    assert not np.any(grid.dynamic_log_odds)


def test_partially_excluded_contact_band_keeps_only_visible_points() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=14.0, height_m=10.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-5.0,
    ))
    pipeline = PerceptionPipeline(_ExcludedProjectionCamera(), grid)
    pipeline._ground_visibility_mask = lambda pose, plane: np.ones(  # type: ignore[method-assign]
        (grid.rows, grid.cols), dtype=bool
    )
    detection = Detection(
        "static_obstacle", 0.9, (20.0, 100.0, 300.0, 220.0),
        ((20.0, 100.0), (300.0, 100.0), (300.0, 220.0),
         (160.0, 170.0), (20.0, 220.0)),
    )
    accepted = pipeline.process(
        [detection], Pose2D(), elapsed_s=0.0,
        ground_plane=GroundPlane(), timestamp_s=0.0,
    )
    assert len(accepted) == 1
    assert accepted[0]["contact_input_pixel_count"] > accepted[0]["contact_pixel_count"]
    assert accepted[0]["contact_excluded_pixel_count"] > 0
    assert all(point[0] > 6.0 for point in accepted[0]["contact_vehicle_xy_m"])
