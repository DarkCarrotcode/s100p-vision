from __future__ import annotations

import json
from pathlib import Path
import zipfile

from PIL import Image
import pytest

from tools.prepare_roadwork_obstacle_yolo import SPLIT_POLICIES, _group_id, prepare_dataset


CATEGORIES = [
    {"id": 1, "name": "Police Officer"},
    {"id": 2, "name": "Police Vehicle"},
    {"id": 3, "name": "Cone"},
    {"id": 4, "name": "Fence"},
    {"id": 5, "name": "Drum"},
    {"id": 6, "name": "Barricade"},
    {"id": 7, "name": "Barrier"},
    {"id": 8, "name": "Work Vehicle"},
    {"id": 9, "name": "Vertical Panel"},
    {"id": 10, "name": "Tubular Marker"},
    {"id": 11, "name": "Arrow Board"},
    {"id": 12, "name": "Bike Lane"},
    {"id": 13, "name": "Work Equipment"},
    {"id": 14, "name": "Worker"},
    {"id": 15, "name": "Other Roadwork Objects"},
    {"id": 16, "name": "Temporary Traffic Control Message Board"},
    {"id": 17, "name": "Temporary Traffic Control Sign"},
]


def _image_record(image_id: int, filename: str, video: str) -> dict:
    return {
        "id": image_id,
        "file_name": filename,
        "width": 100,
        "height": 80,
        "gps": [40.0 + image_id * 0.01, -80.0],
        "city_name": "test",
        "video_info": {"vid_id": video, "seq_id": "000001", "frame_id": "00001.jpg"},
    }


def _annotation(annotation_id: int, image_id: int, category_id: int) -> dict:
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": [10, 10, 20, 20],
        "area": 400,
        "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
        "iscrowd": 0,
    }


def _dataset(image: dict, annotations: list[dict]) -> dict:
    return {"images": [image], "annotations": annotations, "categories": CATEGORIES}


def _write_archive(path: Path, policy: str, train: dict, validation: dict) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(SPLIT_POLICIES[policy]["train"], json.dumps(train))
        archive.writestr(SPLIT_POLICIES[policy]["val"], json.dumps(validation))


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (100, 80), color).save(path)


def test_source_group_falls_back_to_official_pittsburgh_sequence_prefix() -> None:
    assert _group_id({"file_name": "pgh04_1374.JPG"}) == "pgh-sequence:pgh04"
    assert _group_id({"file_name": "pgh04_0249.JPG"}) == "pgh-sequence:pgh04"
    assert _group_id({"file_name": "IMG_4053.JPG"}) == "ungrouped-camera-roll:IMG"


def test_prepare_two_role_candidate_with_group_isolation(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "train.jpg", (10, 20, 30))
    _write_image(images / "val.jpg", (30, 20, 10))
    train = _dataset(
        _image_record(1, "train.jpg", "train-video"),
        [
            _annotation(1, 1, 3),
            _annotation(2, 1, 12),  # ignored Bike Lane
            _annotation(4, 1, 3),  # exact duplicate Cone geometry
        ],
    )
    validation_annotation = _annotation(3, 2, 14)  # Worker
    validation_annotation["segmentation"].append(
        [50, 10, 60, 10, 60, 20, 50, 20]
    )
    validation = _dataset(
        _image_record(2, "val.jpg", "val-video"),
        [validation_annotation],
    )
    archive = tmp_path / "annotations.zip"
    _write_archive(archive, "pittsburgh_domain", train, validation)

    report = prepare_dataset(archive, images, tmp_path / "output")

    assert report["candidate_training_eligible"] is True
    assert report["target_vehicle_deployment_eligible"] is False
    assert report["motion_authorized"] is False
    assert report["cross_split"]["source_group_overlap"] == 0
    assert report["splits"]["train"]["role_polygons"] == {"static_obstacle": 1}
    assert report["splits"]["train"]["ignored_instances"] == {"Bike Lane": 1}
    assert report["splits"]["train"]["duplicate_polygon_parts_removed"] == 1
    assert report["splits"]["train"]["duplicate_polygon_records"] == [{
        "filename": "train.jpg",
        "role": "static_obstacle",
        "kept_annotation_id": 1,
        "removed_annotation_id": 4,
    }]
    assert report["splits"]["val"]["role_polygons"] == {"dynamic_obstacle": 2}
    assert report["splits"]["val"]["multipart_annotations"] == 1
    train_label = Path(report["splits"]["train"]["records"][0]["label"])
    val_label = Path(report["splits"]["val"]["records"][0]["label"])
    assert train_label.read_text(encoding="utf-8").startswith("0 ")
    assert [line.split()[0] for line in val_label.read_text(encoding="utf-8").splitlines()] == ["1", "1"]


def test_known_degenerate_fence_is_explicitly_filtered(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "train.jpg", (10, 20, 30))
    _write_image(images / "val.jpg", (30, 20, 10))
    train = _dataset(
        _image_record(1, "train.jpg", "train-video"), [_annotation(1, 1, 3)]
    )
    degenerate = _annotation(17793, 2, 4)
    degenerate.update({"bbox": [100, 10, 0, 0.2], "area": 0, "segmentation": [[100, 10, 100, 10.2, 100, 10.2]]})
    validation = _dataset(
        _image_record(2, "val.jpg", "val-video"), [degenerate]
    )
    archive = tmp_path / "annotations.zip"
    _write_archive(archive, "pittsburgh_domain", train, validation)

    report = prepare_dataset(archive, images, tmp_path / "output")

    filtered = report["splits"]["val"]["filtered_annotations"]
    assert len(filtered) == 1
    assert filtered[0]["annotation_id"] == 17793
    assert report["splits"]["val"]["empty_images_after_mapping"] == 1


def test_unreviewed_bad_annotation_or_source_group_overlap_fails_closed(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    _write_image(images / "train.jpg", (10, 20, 30))
    _write_image(images / "val.jpg", (30, 20, 10))
    train = _dataset(
        _image_record(1, "train.jpg", "shared-video"), [_annotation(1, 1, 3)]
    )
    validation = _dataset(
        _image_record(2, "val.jpg", "shared-video"), [_annotation(2, 2, 14)]
    )
    archive = tmp_path / "gps.zip"
    _write_archive(archive, "gps", train, validation)
    with pytest.raises(ValueError, match="source group leakage"):
        prepare_dataset(archive, images, tmp_path / "overlap", split_policy="gps")

    validation["annotations"][0]["bbox"][2] = 0
    bad_archive = tmp_path / "bad.zip"
    _write_archive(bad_archive, "pittsburgh_domain", train, validation)
    with pytest.raises(ValueError, match="unexpected invalid annotation 2"):
        prepare_dataset(bad_archive, images, tmp_path / "bad")


def test_incomplete_selective_extraction_provenance_fails_closed(tmp_path: Path) -> None:
    images = tmp_path / "subset" / "images"
    images.mkdir(parents=True)
    _write_image(images / "train.jpg", (10, 20, 30))
    _write_image(images / "val.jpg", (30, 20, 10))
    train = _dataset(
        _image_record(1, "train.jpg", "train-video"), [_annotation(1, 1, 3)]
    )
    validation = _dataset(
        _image_record(2, "val.jpg", "val-video"), [_annotation(2, 2, 14)]
    )
    archive = tmp_path / "annotations.zip"
    _write_archive(archive, "pittsburgh_domain", train, validation)
    selection = images.parent / "all_filenames.txt"
    selection.write_text("train.jpg\nval.jpg\n", encoding="utf-8")
    (images.parent / "selection_report.json").write_text(json.dumps({
        "schema": "roadwork-obstacle-subset-selection/2",
        "total_selected_images": 2,
    }), encoding="utf-8")
    (images.parent / "extraction_report.json").write_text(json.dumps({
        "schema": "remote-zip-selective-extraction/1",
        "complete": False,
        "completed_members": 1,
        "records": [{"member": "images/train.jpg"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="extraction report is incomplete"):
        prepare_dataset(
            archive,
            images,
            tmp_path / "output",
            selection_manifest=selection,
        )
