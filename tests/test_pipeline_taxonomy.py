from __future__ import annotations

from sanitation_vision.geometry import CameraModel, Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.pipeline import (
    DEFAULT_CANDIDATE_LITTER_CLASSES,
    DEFAULT_DYNAMIC_CLASSES,
    DEFAULT_LITTER_CLASSES,
    DEFAULT_STATIC_CLASSES,
    PerceptionPipeline,
)
from sanitation_vision.types import Detection
from sanitation_vision.detectors import LabelMappingDetector


def test_action_oriented_obstacle_labels_route_to_separate_layers() -> None:
    assert "static_obstacle" in DEFAULT_STATIC_CLASSES
    assert "dynamic_obstacle" in DEFAULT_DYNAMIC_CLASSES
    assert "static_obstacle" not in DEFAULT_DYNAMIC_CLASSES


def test_candidate_litter_role_is_disjoint_and_does_not_update_sweepable_layer() -> None:
    assert DEFAULT_CANDIDATE_LITTER_CLASSES.isdisjoint(DEFAULT_LITTER_CLASSES)
    camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12, height_m=10, resolution_m=0.1,
        origin_x_m=-2, origin_y_m=-5,
    ))
    accepted = PerceptionPipeline(camera, grid).process(
        [Detection("candidate_plastic", 0.9, (260.0, 330.0, 360.0, 440.0))],
        Pose2D(), timestamp_s=1.0,
    )
    assert accepted[0]["map_kind"] == "candidate_litter"
    assert float(grid.candidate_litter_score.max()) > 0.0
    assert float(grid.litter_score.max()) == 0.0
    assert "dynamic_obstacle" not in DEFAULT_STATIC_CLASSES


def test_road_hazard_research_label_maps_to_static_obstacle() -> None:
    class Stub:
        def predict(self, _image_path: str):
            return [Detection("road_hazard", 0.8, (10.0, 20.0, 30.0, 40.0))]

    mapped = LabelMappingDetector(Stub(), {"road_hazard": "static_obstacle"})
    result = mapped.predict("unused.png")
    assert [item.label for item in result] == ["static_obstacle"]
