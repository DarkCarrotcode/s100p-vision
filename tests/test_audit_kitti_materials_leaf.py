from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tools.audit_kitti_materials_leaf import LEAF_CLASS_ID, PALETTE, audit_dataset


def _fixture_dataset(tmp_path: Path, *, rgb_mask: bool = False) -> Path:
    root = tmp_path / "KITTI_Materials"
    image_root = root / "train" / "image_2"
    label_root = root / "train" / "semantic"
    image_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    sample_ids = ["scene_a_0000000000", "scene_a_0000000001", "scene_b_0000000000"]
    for index, sample_id in enumerate(sample_ids):
        Image.new("RGB", (12, 8), (40 + index, 50, 60)).save(image_root / f"{sample_id}.png")
        labels = np.zeros((8, 12), dtype=np.uint8)
        if index < 2:
            labels[4:, 2:8] = LEAF_CLASS_ID
        if rgb_mask:
            Image.fromarray(PALETTE[labels], mode="RGB").save(label_root / f"{sample_id}.png")
        else:
            Image.fromarray(labels, mode="L").save(label_root / f"{sample_id}.png")
    for folder, train, val in (
        ("list_folder1", sample_ids[:2], sample_ids[2:]),
        ("list_folder2", [sample_ids[0], sample_ids[2]], [sample_ids[1]]),
    ):
        (root / folder).mkdir()
        (root / folder / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
        (root / folder / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("rgb_mask", [False, True])
def test_audit_is_fail_closed_and_renders_leaf_overlay(tmp_path: Path, rgb_mask: bool) -> None:
    root = _fixture_dataset(tmp_path, rgb_mask=rgb_mask)
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("marker.txt", "fixture")
    output = tmp_path / "audit"
    report = audit_dataset(
        root,
        output=output,
        source_archive=archive,
        expected_archive_bytes=archive.stat().st_size,
        review_images=2,
    )
    assert report["integrity"]["images"] == 3
    assert report["leaf"]["images_with_leaf"] == 2
    assert report["leaf"]["pixels"] == 48
    assert report["semantic_gate"]["training_eligible"] is False
    assert report["provenance"]["archive"]["crc_check"] == "passed"
    assert (output / "report.json").is_file()
    assert (output / "records.csv").is_file()
    assert (output / "review" / "top_leaf_pixels.jpg").is_file()
    assert (output / "review" / "lowest_leaf_regions.jpg").is_file()
    assert (output / "review" / "scene_representatives.jpg").is_file()


def test_sample_overlap_fails_closed(tmp_path: Path) -> None:
    root = _fixture_dataset(tmp_path)
    with (root / "list_folder1" / "val.txt").open("a", encoding="utf-8") as stream:
        stream.write("scene_a_0000000000\n")
    with pytest.raises(ValueError, match="train/val sample overlap"):
        audit_dataset(root, output=tmp_path / "audit")


def test_unknown_rgb_colour_fails_closed(tmp_path: Path) -> None:
    root = _fixture_dataset(tmp_path, rgb_mask=True)
    mask_path = root / "train" / "semantic" / "scene_a_0000000000.png"
    mask = np.asarray(Image.open(mask_path)).copy()
    mask[0, 0] = [1, 2, 3]
    Image.fromarray(mask, mode="RGB").save(mask_path)
    with pytest.raises(ValueError, match="unknown colours"):
        audit_dataset(root, output=tmp_path / "audit")
