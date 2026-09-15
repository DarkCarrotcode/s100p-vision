from __future__ import annotations

import json
from pathlib import Path
import tempfile

from PIL import Image
import pytest

from tools.prepare_shared_student_yolo import prepare_shared_dataset


def _dataset(root: Path, *, bad_box: bool = False) -> None:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        Image.new("RGB", (8, 8), (10 + len(split), 20, 30)).save(root / "images" / split / f"{split}.png")
        label = "0 0.5 0.5 0.2 0.2\n" if bad_box else "0 0.1 0.1 0.9 0.1 0.9 0.9\n"
        (root / "labels" / split / f"{split}.txt").write_text(label, encoding="utf-8")


def _goose_reports(root: Path) -> tuple[Path, Path]:
    reports = []
    for task, prefix, label_line in (
        ("leaf", "leaf", "0 0.1 0.1 0.9 0.1 0.9 0.9\n"),
        ("obstacle", "obstacle", "1 0.2 0.2 0.8 0.2 0.8 0.8\n"),
    ):
        payload = {"train": {"records": []}, "validation": {"records": []}}
        for split in ("train", "val"):
            image = root / f"goose_{split}.png"
            if not image.exists():
                Image.new("RGB", (8, 8), (40 + len(split), 50, 60)).save(image)
            label = root / f"{prefix}_{split}.txt"
            label.write_text(label_line, encoding="utf-8")
            report_split = "validation" if split == "val" else split
            payload[report_split]["records"].append({"source_image": str(image), "label": str(label)})
        report = root / f"{task}.json"
        report.write_text(json.dumps(payload), encoding="utf-8")
        reports.append(report)
    return reports[0], reports[1]


def test_shared_dataset_merges_classes_balances_train_and_preserves_test() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        taco = root / "taco"
        _dataset(taco)
        leaf, obstacle = _goose_reports(root)
        report = prepare_shared_dataset(taco, leaf, obstacle, root / "out", seed=7)
        assert report["unique_images"] == {"train": 2, "val": 2, "test": 1}
        assert report["manifest_records"] == {"train": 2, "val": 2, "test": 1}
        assert report["domain_manifests"] == {"val_goose.txt": 1, "val_taco.txt": 1, "test_taco.txt": 1}
        assert report["instances"]["train"] == {"litter": 1, "leaf": 1, "dynamic_obstacle": 1}
        goose_label = next((root / "out" / "labels" / "train").glob("goose_*.txt"))
        assert {line.split()[0] for line in goose_label.read_text().splitlines()} == {"1", "3"}


def test_shared_dataset_rejects_detection_boxes() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        taco = root / "taco"
        _dataset(taco, bad_box=True)
        leaf, obstacle = _goose_reports(root)
        with pytest.raises(ValueError, match="segmentation polygon required"):
            prepare_shared_dataset(taco, leaf, obstacle, root / "out")


def test_shared_dataset_clips_only_tiny_boundary_rounding_error() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        taco = root / "taco"
        _dataset(taco)
        label = taco / "labels" / "train" / "train.txt"
        label.write_text("0 -0.00025 0.1 1.0002 0.1 0.9 0.9\n", encoding="utf-8")
        leaf, obstacle = _goose_reports(root)
        report = prepare_shared_dataset(taco, leaf, obstacle, root / "out")
        taco_record = next(item for item in report["records"]["train"] if item["source"] == "taco")
        assert taco_record["boundary_values_clipped"] == 2
        target = Path(taco_record["image"]).parents[2] / "labels" / "train" / (Path(taco_record["image"]).stem + ".txt")
        values = [float(value) for value in target.read_text().split()[1:]]
        assert min(values) == 0.0 and max(values) == 1.0
