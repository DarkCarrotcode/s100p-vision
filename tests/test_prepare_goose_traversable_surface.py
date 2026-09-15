from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.prepare_goose_traversable_surface import prepare


def _pair(root: Path, sequence: str, stem: str, mask: np.ndarray, color: int) -> None:
    image_dir = root / "images" / sequence
    label_dir = root / "labels" / sequence
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (mask.shape[1], mask.shape[0]), (color, color, color)).save(
        image_dir / f"{stem}.png"
    )
    Image.fromarray(mask.astype(np.uint8), mode="L").save(
        label_dir / f"{stem}.png"
    )


def test_prepare_surface_maps_only_policy_classes_and_separates_sequences(
    tmp_path: Path,
) -> None:
    train_root = tmp_path / "train"
    validation_root = tmp_path / "validation"
    train_mask = np.asarray([[23, 21, 39], [24, 31, 14]], dtype=np.uint8)
    validation_mask = np.asarray([[3, 7, 9], [11, 0, 30]], dtype=np.uint8)
    _pair(train_root, "train_sequence", "one", train_mask, 20)
    _pair(validation_root, "validation_sequence", "two", validation_mask, 40)

    report = prepare([train_root], [validation_root], tmp_path / "output")

    converted = np.asarray(Image.open(report["train"]["records"][0]["source_mask"]))
    assert converted.tolist() == [[1, 1, 0], [1, 1, 0]]
    assert report["sequence_overlap"] == []
    assert report["content_sha256_overlap"] == []
    assert report["qualified_for_target_vehicle"] is False
    assert report["train"]["source_class_pixels"]["asphalt"] == 1


def test_prepare_surface_rejects_sequence_leakage(tmp_path: Path) -> None:
    train_root = tmp_path / "train"
    validation_root = tmp_path / "validation"
    mask = np.full((2, 3), 23, dtype=np.uint8)
    _pair(train_root, "shared", "one", mask, 20)
    _pair(validation_root, "shared", "two", mask, 40)

    with pytest.raises(ValueError, match="train/validation leakage"):
        prepare([train_root], [validation_root], tmp_path / "output")


def test_sweepable_hardscape_policy_excludes_soil_and_gravel(tmp_path: Path) -> None:
    train_root = tmp_path / "train"
    validation_root = tmp_path / "validation"
    mask = np.asarray([[23, 21, 39], [24, 31, 5]], dtype=np.uint8)
    _pair(train_root, "train_sequence", "one", mask, 20)
    _pair(validation_root, "validation_sequence", "two", mask, 40)

    report = prepare(
        [train_root], [validation_root], tmp_path / "output",
        policy="sweepable_hardscape_context",
    )

    converted = np.asarray(Image.open(report["train"]["records"][0]["source_mask"]))
    assert converted.tolist() == [[1, 1, 0], [0, 0, 0]]
    assert report["surface_policy"] == "sweepable_hardscape_context"
