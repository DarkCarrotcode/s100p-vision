from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from tools.prepare_lost_and_found_yolo import (
    crop_segments,
    hazard_segments,
    source_image_for,
    split_official_train_sequences,
)


def records() -> list[dict[str, object]]:
    rows = []
    for location in ("a", "b"):
        for sequence in range(5):
            rows.append(
                {
                    "split": "train",
                    "location": location,
                    "sequence": f"{location}::{sequence:06d}",
                }
            )
    rows.append({"split": "test", "location": "c", "sequence": "c::000000"})
    return rows


def test_group_split_is_deterministic_disjoint_and_location_stratified() -> None:
    train_a, val_a = split_official_train_sequences(records(), 0.2, 19)
    train_b, val_b = split_official_train_sequences(records(), 0.2, 19)
    assert (train_a, val_a) == (train_b, val_b)
    assert not train_a & val_a
    assert len(train_a) == 8
    assert len(val_a) == 2
    assert {value.split("::")[0] for value in val_a} == {"a", "b"}


def test_group_split_rejects_invalid_fraction() -> None:
    with pytest.raises(ValueError, match="validation_fraction"):
        split_official_train_sequences(records(), 0.5, 1)


def test_hazard_segments_preserve_tiny_component_with_bbox_fallback() -> None:
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[2:4, 3:8] = 1
    mask[10:16, 20:27] = 1
    segments = hazard_segments(mask, simplify_pixels=3.0)
    assert len(segments) == 2
    assert all(segment.shape[1] == 2 and len(segment) >= 3 for segment in segments)
    assert np.min(segments[1][:, 0]) == 3


def test_crop_segments_removes_hazard_outside_fixed_road_band() -> None:
    mask = np.zeros((1024, 2048), dtype=np.uint8)
    mask[100:120, 100:130] = 2
    mask[300:330, 200:240] = 2
    segments = crop_segments(mask, (0, 256, 2048, 1024), 1.0)
    assert len(segments) == 1
    assert np.min(segments[0][:, 1]) == 44


def test_source_image_for_supports_split_flat_extraction_layout(tmp_path: Path) -> None:
    image = tmp_path / "test_flat" / "01_scene_000001_000020_leftImg8bit.png"
    image.parent.mkdir()
    image.write_bytes(b"image")
    record = {
        "split": "test",
        "location": "01_scene",
        "sequence": "01_scene::000001",
        "label_ids": str(
            tmp_path / "01_scene_000001_000020_gtCoarse_labelIds.png"
        ),
    }
    assert source_image_for(record, tmp_path) == image
