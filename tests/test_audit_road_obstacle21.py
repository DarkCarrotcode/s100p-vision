from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tools.audit_road_obstacle21 import COLOR_BY_ID


def test_official_label_palette_contract() -> None:
    assert COLOR_BY_ID == {0: (255, 255, 255), 1: (255, 102, 0), 255: (0, 0, 0)}


def test_palette_round_trip_fixture(tmp_path: Path) -> None:
    labels = np.asarray([[0, 1, 255]], dtype=np.uint8)
    color = np.zeros((1, 3, 3), dtype=np.uint8)
    for value, rgb in COLOR_BY_ID.items():
        color[labels == value] = rgb
    path = tmp_path / "mask.png"
    Image.fromarray(color, mode="RGB").save(path)
    decoded = np.asarray(Image.open(path))
    assert decoded.tolist() == [[[255, 255, 255], [255, 102, 0], [0, 0, 0]]]
