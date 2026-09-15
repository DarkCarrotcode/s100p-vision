from __future__ import annotations

import json
from pathlib import Path
import zipfile

from tools.audit_roadwork_annotations import (
    GPS_TRAIN_MEMBER,
    GPS_VAL_MEMBER,
    audit_archive,
)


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


def _dataset(name: str, latitude: float, category_id: int) -> dict:
    return {
        "images": [{
            "id": 1,
            "file_name": f"{name}.jpg",
            "width": 100,
            "height": 80,
            "gps": [latitude, -80.0],
            "city_name": "test-city",
            "video_info": {"vid_id": "shared-video", "seq_id": name, "frame_id": "1"},
        }],
        "annotations": [{
            "id": 1,
            "image_id": 1,
            "category_id": category_id,
            "bbox": [10, 10, 20, 20],
            "area": 400,
            "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
            "iscrowd": 0,
        }],
        "categories": CATEGORIES,
    }


def _archive(path: Path, train: dict, validation: dict) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(GPS_TRAIN_MEMBER, json.dumps(train))
        archive.writestr(GPS_VAL_MEMBER, json.dumps(validation))


def test_valid_annotations_pass_but_images_keep_training_source_pending(tmp_path: Path) -> None:
    path = tmp_path / "annotations.zip"
    _archive(path, _dataset("train", 40.0, 3), _dataset("val", 40.01, 14))
    report = audit_archive(path)
    assert report["annotations_qualified"] is True
    assert report["training_source_qualified"] is False
    assert report["splits"]["train"]["mapped_role_instances"]["static_obstacle"] == 1
    assert report["splits"]["validation"]["mapped_role_instances"]["dynamic_obstacle"] == 1
    assert report["cross_split"]["video_overlap"] == 1
    assert report["cross_split"]["sequence_overlap"] == 0
    assert report["cross_split"]["gps_separation"]["pairs_below_threshold"] == 0
    assert report["checks"]["gps_separation_claim_fully_verifiable"] is True


def test_close_gps_or_broken_polygon_fails_annotation_gate(tmp_path: Path) -> None:
    path = tmp_path / "annotations.zip"
    train = _dataset("train", 40.0, 3)
    validation = _dataset("val", 40.0001, 14)
    validation["annotations"][0]["segmentation"] = [[1, 2, 3]]
    _archive(path, train, validation)
    report = audit_archive(path)
    assert report["annotations_qualified"] is False
    assert report["checks"]["gps_separation_claim_met"] is False
    assert report["splits"]["validation"]["integrity"]["invalid_segmentation_count"] == 1
