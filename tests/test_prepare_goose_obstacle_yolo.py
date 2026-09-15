from __future__ import annotations

import numpy as np

from tools.prepare_goose_obstacle_yolo import (
    DYNAMIC_OBSTACLE_IDS,
    STATIC_OBSTACLE_IDS,
    group_segments,
)


def test_obstacle_taxonomy_groups_are_disjoint() -> None:
    assert STATIC_OBSTACLE_IDS
    assert DYNAMIC_OBSTACLE_IDS
    assert not STATIC_OBSTACLE_IDS & DYNAMIC_OBSTACLE_IDS


def test_extracts_static_and_dynamic_regions_separately() -> None:
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 39  # wall
    mask[45:70, 60:90] = 14  # person

    static = group_segments(mask, STATIC_OBSTACLE_IDS, minimum_area=100)
    dynamic = group_segments(mask, DYNAMIC_OBSTACLE_IDS, minimum_area=100)

    assert len(static) == 1
    assert len(dynamic) == 1


def test_ignores_drivable_asphalt() -> None:
    mask = np.full((40, 50), 23, dtype=np.uint8)

    assert not group_segments(mask, STATIC_OBSTACLE_IDS, minimum_area=10)
    assert not group_segments(mask, DYNAMIC_OBSTACLE_IDS, minimum_area=10)
