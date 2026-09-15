from __future__ import annotations

import numpy as np

from sanitation_vision.geometry import GroundPlane, Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.pipeline import PerceptionPipeline
from sanitation_vision.types import Detection


class _SyntheticProjectionCamera:
    width = 100
    height = 100

    @staticmethod
    def pixels_to_vehicle_ground(points, ground_plane=None):
        # Lower image rows represent closer contacts. Horizontal pixels map
        # to lateral position, retaining contact-point left/centre/right order.
        return [
            (10.0 - float(v) / 10.0, (50.0 - float(u)) / 10.0)
            for u, v in points
        ]


def _obstacle(bottom_v: float) -> Detection:
    return Detection(
        label="cone",
        score=0.95,
        bbox_xyxy=(45.0, bottom_v - 10.0, 55.0, bottom_v),
    )


def test_pipeline_does_not_clear_static_obstacle_hidden_by_current_foreground() -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12.0,
        height_m=8.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-4.0,
    ))
    pipeline = PerceptionPipeline(_SyntheticProjectionCamera(), grid)
    pipeline._ground_visibility_mask = lambda pose, plane: np.ones(  # type: ignore[method-assign]
        (grid.rows, grid.cols), dtype=bool
    )
    pose = Pose2D(1.0, 0.0, 0.0)
    plane = GroundPlane()

    pipeline.process([_obstacle(40.0)], pose, elapsed_s=0.0, ground_plane=plane, timestamp_s=0.0)
    far_cell = grid.world_to_cell(7.0, 0.0)
    assert far_cell is not None
    assert int(grid.static_hits[far_cell]) == 1

    for timestamp in (1.1, 1.2, 1.3):
        projected = pipeline.process(
            [_obstacle(60.0)],
            pose,
            elapsed_s=0.1,
            ground_plane=plane,
            timestamp_s=timestamp,
        )
        assert projected[0]["occlusion_shadow_cells"] > 0
        assert projected[0]["contact_geometry"] == "bbox_bottom_three_point"
        assert projected[0]["contact_pixel_count"] == 3
        assert projected[0]["contact_projected_count"] == 3

    assert int(grid.static_hits[far_cell]) == 1
    assert int(grid.static_visible_misses[far_cell]) == 0
    assert float(grid.probabilities(False)[far_cell]) > 0.62

    for timestamp in (2.1, 2.2):
        pipeline.process([], pose, elapsed_s=0.1, ground_plane=plane, timestamp_s=timestamp)
    pipeline.process([], pose, elapsed_s=0.1, ground_plane=plane, timestamp_s=2.3)
    assert int(grid.static_hits[far_cell]) == 0
