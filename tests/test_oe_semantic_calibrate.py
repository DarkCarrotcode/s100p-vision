from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE_PATH = Path(__file__).parents[1] / "tools" / "oe_semantic_calibrate.py"
SPEC = importlib.util.spec_from_file_location("oe_semantic_calibrate", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_direct_resize_produces_rgb_chw_float32() -> None:
    bgr = np.zeros((2, 4, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10
    bgr[:, :, 1] = 20
    bgr[:, :, 2] = 30

    tensor = MODULE.direct_resize_rgb_chw(bgr, width=6, height=4)

    assert tensor.shape == (3, 4, 6)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert np.allclose(tensor[:, 0, 0], np.asarray([30, 20, 10]) / 255.0)


@pytest.mark.parametrize("width,height", [(0, 4), (4, 0), (5, 4), (4, 5)])
def test_direct_resize_rejects_invalid_nv12_dimensions(
    width: int, height: int
) -> None:
    with pytest.raises(ValueError, match="even"):
        MODULE.direct_resize_rgb_chw(
            np.zeros((4, 4, 3), dtype=np.uint8), width=width, height=height
        )


def test_direct_resize_does_not_letterbox() -> None:
    bgr = np.full((2, 8, 3), 255, dtype=np.uint8)
    tensor = MODULE.direct_resize_rgb_chw(bgr, width=4, height=4)
    assert float(tensor.min()) == pytest.approx(1.0)
    assert float(tensor.max()) == pytest.approx(1.0)
