import json
from copy import deepcopy
from pathlib import Path

import pytest

from tools.compare_lost_and_found_conversions import compare_reports


def record(token: str, split: str) -> dict:
    return {
        "source_image_sha256": f"source-image-{token}",
        "source_mask_sha256": f"source-mask-{token}",
        "image_sha256": f"image-{token}",
        "label_sha256": f"label-{token}",
        "location": "location",
        "sequence": f"location::{split}",
        "instances": 1,
        "source_image": f"old/{token}.png",
        "source_mask": f"mask/{token}.png",
        "image": f"converted/{split}/{token}.jpg",
        "label": f"converted/{split}/{token}.txt",
    }


def report(subset: str, official_test_complete: bool) -> dict:
    return {
        "schema": "lost-and-found-yolo-conversion/1",
        "seed": 7,
        "validation_fraction_within_official_train": 0.2,
        "crop_xyxy": [0, 256, 2048, 1024],
        "output_size_wh": [1024, 384],
        "simplify_pixels_at_source_resolution": 1.0,
        "source_subset": subset,
        "official_test_complete": official_test_complete,
        "splits": {
            "train": {"records": [record("a", "train")]},
            "val": {"records": [record("b", "val")]},
            "test": {"records": [record("c", "test")] if official_test_complete else []},
        },
    }


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_compare_accepts_path_changes_but_identical_content(tmp_path: Path) -> None:
    old = report("train", False)
    new = report("all", True)
    new["splits"]["train"]["records"][0]["image"] = "new-root/train/a.jpg"
    result = compare_reports(write(tmp_path / "old.json", old), write(tmp_path / "new.json", new))
    assert result["passed"] is True
    assert result["official_test_records"] == 1
    assert result["splits"]["train"]["identical"] is True


def test_compare_detects_content_drift(tmp_path: Path) -> None:
    old = report("train", False)
    new = report("all", True)
    new["splits"]["val"]["records"][0]["label_sha256"] = "changed"
    result = compare_reports(write(tmp_path / "old.json", old), write(tmp_path / "new.json", new))
    assert result["passed"] is False
    assert result["splits"]["val"]["content_mismatches"] == 1


def test_compare_rejects_configuration_drift(tmp_path: Path) -> None:
    old = report("train", False)
    new = report("all", True)
    new["crop_xyxy"] = [0, 0, 2048, 1024]
    with pytest.raises(ValueError, match="configuration drift"):
        compare_reports(write(tmp_path / "old.json", old), write(tmp_path / "new.json", new))


def test_compare_rejects_nonsealed_baseline(tmp_path: Path) -> None:
    old = report("all", True)
    new = deepcopy(old)
    with pytest.raises(ValueError, match="sealed train-only"):
        compare_reports(write(tmp_path / "old.json", old), write(tmp_path / "new.json", new))
