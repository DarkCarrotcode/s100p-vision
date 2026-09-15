from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tools.evaluate_road_obstacle21_onnx import detections_to_mask


@dataclass
class FakeDetection:
    label: str
    polygon: tuple[tuple[float, float], ...]


def test_detections_to_mask_rasterizes_only_valid_hazard_polygons() -> None:
    detections = [FakeDetection("road_hazard", ((1, 1), (4, 1), (4, 4), (1, 4)))]
    mask = detections_to_mask(detections, 8, 8)
    assert mask.dtype == np.bool_
    assert mask.shape == (8, 8)
    assert mask[2, 2]
    assert not mask[0, 0]


def test_detections_to_mask_ignores_empty_polygon() -> None:
    mask = detections_to_mask([FakeDetection("road_hazard", ())], 3, 2)
    assert not mask.any()
