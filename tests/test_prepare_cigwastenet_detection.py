from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tools.audit_yolo_obb_dataset import audit_dataset
from tools.prepare_cigwastenet_detection import prepare


def build_source(root: Path) -> tuple[Path, Path]:
    root.mkdir()
    (root / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "names:\n  0: cig_butt\n  1: non_cig_butt\n",
        encoding="utf-8",
    )
    for index, split in enumerate(("train", "valid", "test")):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        name = f"image-{index}.rf.hash{index}"
        Image.new("RGB", (20, 20), (index * 50, 20, 90)).save(
            image_dir / f"{name}.png"
        )
        (label_dir / f"{name}.txt").write_text(
            "0 0.2 0.3 0.8 0.3 0.8 0.7 0.2 0.7\n",
            encoding="utf-8",
        )
    audit, _ = audit_dataset(root, repository_commit="a" * 40)
    audit_path = root.parent / "audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    return root, audit_path


def test_prepares_axis_aligned_detection_boxes_and_binds_audit(tmp_path: Path) -> None:
    source, audit = build_source(tmp_path / "source")
    output = tmp_path / "output"
    report = prepare(
        source,
        audit,
        output,
        repository_commit="a" * 40,
    )
    assert report["splits"]["train"]["litter_boxes"] == 1
    assert report["hard_linked_images"] + report["copied_images"] == 3
    assert report["semantic_training_eligible"] is False
    assert (output / "labels" / "train" / "image-0.rf.hash0.txt").read_text(
        encoding="utf-8"
    ).strip() == "0 0.500000000 0.500000000 0.600000000 0.400000000"
    assert (output / "dataset.yaml").is_file()
