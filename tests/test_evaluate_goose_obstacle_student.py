from __future__ import annotations

import numpy as np
import pytest

from tools.evaluate_goose_obstacle_student import truth_masks


def test_truth_masks_separate_static_and_dynamic_pixels() -> None:
    labels = np.asarray([[23, 39, 14], [5, 22, 12]], dtype=np.uint8)

    static, dynamic = truth_masks(labels)

    assert static.tolist() == [[False, True, False], [False, True, False]]
    assert dynamic.tolist() == [[False, False, True], [False, False, True]]


def test_truth_masks_reject_color_image() -> None:
    with pytest.raises(ValueError, match="two-dimensional"):
        truth_masks(np.zeros((3, 3, 3), dtype=np.uint8))
