from __future__ import annotations

from pathlib import Path

import pytest

from tools.predict_vehicle_validation import select_validation_frames


def test_select_validation_frames_reads_only_validation_split(tmp_path: Path) -> None:
    capture = {
        "frames": [
            {"image_id": "train", "capture_group": "g-train", "image": "a.jpg", "sha256": "a"},
            {"image_id": "val", "capture_group": "g-val", "image": "b.jpg", "sha256": "b"},
            {"image_id": "test", "capture_group": "g-test", "image": "c.jpg", "sha256": "c"},
        ]
    }
    splits = {"g-train": "train", "g-val": "val", "g-test": "test"}
    selected = select_validation_frames(capture, splits, tmp_path, verify_files=False)
    assert [row["image_id"] for row in selected] == ["val"]


def test_select_validation_frames_requires_every_group_assignment(tmp_path: Path) -> None:
    capture = {
        "frames": [
            {"image_id": "val", "capture_group": "g-val", "image": "b.jpg", "sha256": "b"}
        ]
    }
    with pytest.raises(ValueError, match="no split assignment"):
        select_validation_frames(capture, {}, tmp_path, verify_files=False)


def test_select_validation_frames_rejects_changed_image(tmp_path: Path) -> None:
    image = tmp_path / "b.jpg"
    image.write_bytes(b"changed")
    capture = {
        "frames": [
            {"image_id": "val", "capture_group": "g-val", "image": "b.jpg", "sha256": "expected"}
        ]
    }
    with pytest.raises(ValueError, match="missing or changed"):
        select_validation_frames(capture, {"g-val": "val"}, tmp_path)

