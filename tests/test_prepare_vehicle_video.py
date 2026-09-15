from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tools.prepare_vehicle_video import (
    dataset_fingerprint,
    frame_novelty,
    safe_name,
    resolve_video_conditions,
    select_temporal_candidates,
    stable_group_split,
)


def test_group_split_is_deterministic_and_group_atomic() -> None:
    first = stable_group_split("2026-09-03__route-a", seed=42)
    assert first in {"train", "val", "test"}
    assert stable_group_split("2026-09-03__route-a", seed=42) == first


def test_split_rejects_invalid_ratios() -> None:
    with pytest.raises(ValueError):
        stable_group_split("route", train_ratio=0.9, val_ratio=0.2)


def test_temporal_selection_covers_every_bin() -> None:
    candidates = [
        {"frame_index": index, "selection_score": float(index % 3)} for index in range(12)
    ]
    selected = select_temporal_candidates(candidates, 4)
    assert [item["frame_index"] for item in selected] == [2, 5, 8, 11]


def test_novelty_is_normalized() -> None:
    black = np.zeros((2, 2), dtype=np.uint8)
    white = np.full((2, 2), 255, dtype=np.uint8)
    assert frame_novelty(None, black) == 1.0
    assert frame_novelty(black, white) == pytest.approx(1.0)
    assert frame_novelty(black, black) == 0.0


def test_safe_name_rejects_empty_and_normalizes_spaces() -> None:
    assert safe_name("route a/1") == "route_a_1"
    with pytest.raises(ValueError):
        safe_name("///")


def test_per_video_conditions_override_global_tags() -> None:
    video = Path("route_wet.mp4")
    assert resolve_video_conditions(video, "group", ["day"], {"route_wet.mp4": ["wet", "backlight"]}) == ["backlight", "wet"]
    assert resolve_video_conditions(video, "group", ["day"], {}) == ["day"]


def test_dataset_fingerprint_binds_capture_provenance_but_not_row_order() -> None:
    frames = [
        {
            "image_id": "b", "sha256": "hb", "capture_group": "g2",
            "capture_session": "s2", "capture_route": "r2", "camera_id": "front",
            "split": "test", "conditions": ["wet", "day"],
        },
        {
            "image_id": "a", "sha256": "ha", "capture_group": "g1",
            "capture_session": "s1", "capture_route": "r1", "camera_id": "front",
            "split": "train", "conditions": ["dry"],
        },
    ]
    baseline = dataset_fingerprint(frames)
    assert dataset_fingerprint(list(reversed(frames))) == baseline
    changed = [dict(row) for row in frames]
    changed[0]["capture_route"] = "another-route"
    assert dataset_fingerprint(changed) != baseline
