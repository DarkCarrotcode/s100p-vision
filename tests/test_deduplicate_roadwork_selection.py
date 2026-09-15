from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zlib

from tools.deduplicate_roadwork_selection import deduplicate_selection


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    images = tmp_path / "images"
    images.mkdir()
    payloads = {"train-a.jpg": b"same", "train-b.jpg": b"same", "val.jpg": b"val"}
    for name, data in payloads.items():
        (images / name).write_bytes(data)
    base_record = {
        "city": "pittsburgh",
        "features": ["role:static_obstacle"],
        "class_counts": {"Cone": 1},
        "role_counts": {"static_obstacle": 1},
    }
    train = [
        {**base_record, "filename": name, "image_id": index, "group": f"g{index}"}
        for index, name in enumerate(("train-a.jpg", "train-b.jpg"), 1)
    ]
    validation = [{
        **base_record, "filename": "val.jpg", "image_id": 3, "group": "vg",
    }]
    selection = {
        "schema": "roadwork-obstacle-subset-selection/2",
        "split_policy": "pittsburgh_domain",
        "requested_images": {"train": 2, "val": 1},
        "splits": {
            "train": {"records": train, "selected_images": 2},
            "val": {"records": validation, "selected_images": 1},
        },
        "total_selected_images": 3,
        "target_vehicle_deployment_eligible": False,
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    records = []
    for name, data in payloads.items():
        records.append({
            "member": f"images/{name}",
            "output": str(images / name),
            "size_bytes": len(data),
            "sha256": _sha(data),
            "crc32": f"{zlib.crc32(data) & 0xFFFFFFFF:08x}",
            "compression": 8,
            "http": {"source": "test", "attempts": 1},
        })
    extraction = {
        "schema": "remote-zip-selective-extraction/1",
        "complete": True,
        "completed_members": 3,
        "requested_members": 3,
        "records": records,
    }
    extraction_path = tmp_path / "extraction.json"
    extraction_path.write_text(json.dumps(extraction), encoding="utf-8")
    return selection_path, extraction_path, images


def test_deduplicate_selection_keeps_validation_and_first_train_hash(tmp_path: Path) -> None:
    selection, extraction, images = _fixture(tmp_path)
    report = deduplicate_selection(selection, extraction, images, tmp_path / "output")
    assert report["schema"] == "roadwork-obstacle-subset-selection/3"
    assert report["splits"]["train"]["selected_images"] == 1
    assert report["splits"]["val"]["selected_images"] == 1
    assert report["splits"]["train"]["records"][0]["filename"] == "train-a.jpg"
    assert report["content_deduplication"]["dropped_train_images"] == 1
    output_extraction = json.loads(
        (tmp_path / "output" / "extraction_report.json").read_text(encoding="utf-8")
    )
    assert output_extraction["complete"] is True
    assert output_extraction["completed_members"] == 2
    assert len(list((tmp_path / "output" / "images").iterdir())) == 2


def test_deduplicate_selection_rejects_incomplete_extraction(tmp_path: Path) -> None:
    selection, extraction, images = _fixture(tmp_path)
    value = json.loads(extraction.read_text(encoding="utf-8"))
    value["complete"] = False
    extraction.write_text(json.dumps(value), encoding="utf-8")
    try:
        deduplicate_selection(selection, extraction, images, tmp_path / "output")
    except ValueError as error:
        assert "incomplete" in str(error)
    else:
        raise AssertionError("incomplete extraction must be rejected")
    assert not (tmp_path / "output").exists()
