from __future__ import annotations

from pathlib import Path

from PIL import Image

from tools.audit_yolo_obb_dataset import audit_dataset, parse_obb_label


def write_dataset(root: Path, *, duplicate: bool = False) -> Path:
    root.mkdir()
    (root / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "names:\n  0: cig_butt\n  1: non_cig_butt\n",
        encoding="utf-8",
    )
    colors = {"train": (255, 0, 0), "valid": (0, 255, 0), "test": (0, 0, 255)}
    for index, split in enumerate(("train", "valid", "test")):
        images = root / split / "images"
        labels = root / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        color = colors[split]
        if duplicate and split == "test":
            color = colors["train"]
        name = f"source-{index}.rf.hash{index}"
        Image.new("RGB", (16, 12), color).save(images / f"{name}.png")
        (labels / f"{name}.txt").write_text(
            f"{index % 2} 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
            encoding="utf-8",
        )
    return root


def test_valid_obb_dataset_passes_structural_audit(tmp_path: Path) -> None:
    report, records = audit_dataset(
        write_dataset(tmp_path / "dataset"),
        repository_commit="a" * 40,
    )
    assert report["structural_audit_passed"] is True
    assert report["summary"]["image_count"] == 3
    assert report["summary"]["instance_count"] == 3
    assert report["qualified_for_sanitation_leaf_training"] is False
    assert len(records) == 3


def test_exact_image_crossing_splits_fails(tmp_path: Path) -> None:
    report, _ = audit_dataset(
        write_dataset(tmp_path / "dataset", duplicate=True),
        repository_commit="b" * 40,
    )
    assert report["structural_audit_passed"] is False
    assert report["checks"]["no_exact_image_content_crosses_splits"] is False
    assert report["split_integrity"]["exact_cross_split_group_count"] == 1


def test_invalid_obb_geometry_is_rejected(tmp_path: Path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text(
        "0 0.1 0.1 0.9 0.9 0.1 0.9 0.9 0.1\n"
        "1 0.2 0.2 0.2 0.2 0.8 0.8 0.2 0.8\n",
        encoding="utf-8",
    )
    records, errors = parse_obb_label(label, {0: "a", 1: "b"})
    assert records == []
    assert any("self-intersecting" in error for error in errors)
    assert any("repeated" in error for error in errors)
