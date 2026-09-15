from __future__ import annotations

import numpy as np

from tools.evaluate_goose_leaf_student import polygons_to_mask


def test_polygons_to_mask_rasterizes_and_clips() -> None:
    mask = polygons_to_mask(
        [np.asarray([[-3.0, -2.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0]])],
        width=8,
        height=7,
    )

    assert mask.shape == (7, 8)
    assert mask.dtype == np.bool_
    assert mask[2, 2]
    assert not mask[6, 7]


def test_polygons_to_mask_ignores_degenerate_polygons() -> None:
    mask = polygons_to_mask([np.asarray([[1.0, 1.0], [2.0, 2.0]])], width=5, height=5)

    assert not mask.any()
