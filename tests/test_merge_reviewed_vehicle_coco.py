from __future__ import annotations

from copy import deepcopy

import pytest

from tools.create_review_signoff import build_signoff_template
from tools.merge_reviewed_vehicle_coco import (
    ReviewedCocoMergeError,
    merge_reviewed_coco,
)


CATEGORIES = [
    {"id": 1, "name": "litter"},
    {"id": 2, "name": "leaf"},
    {"id": 3, "name": "static_obstacle"},
    {"id": 4, "name": "dynamic_obstacle"},
]


def fixture() -> tuple[dict, dict, dict, dict]:
    frames = [
        {
            "image_id": "dev",
            "image": "frames/dev.jpg",
            "width": 100,
            "height": 80,
            "capture_group": "group-dev",
            "sha256": "a" * 64,
            "timestamp_s": 1.0,
        },
        {
            "image_id": "test",
            "image": "frames/test.jpg",
            "width": 100,
            "height": 80,
            "capture_group": "group-test",
            "sha256": "b" * 64,
            "timestamp_s": 2.0,
        },
    ]
    capture = {
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_sha256": "f" * 64,
        "frames": frames,
    }
    splits = {"group-dev": "train", "group-test": "test"}
    development = {
        "categories": CATEGORIES,
        "images": [{"id": 9, "source_image_id": "dev", **frames[0]}],
        "annotations": [
            {
                "id": 31,
                "image_id": 9,
                "category_id": 1,
                "bbox": [1, 2, 10, 12],
                "segmentation": [[1, 2, 11, 2, 11, 14, 1, 14]],
                "score": 0.8,
                "source_model": "reviewed-development-suggestion",
            }
        ],
    }
    test = {
        "categories": CATEGORIES,
        "images": [{"id": 5, "source_image_id": "test", **frames[1]}],
        "annotations": [
            {
                "id": 7,
                "image_id": 5,
                "category_id": 2,
                "bbox": [3, 4, 8, 9],
                "segmentation": [[3, 4, 11, 4, 11, 13, 3, 13]],
            }
        ],
    }
    return capture, splits, development, test


def test_merge_preserves_partition_and_remaps_ids() -> None:
    capture, splits, development, test = fixture()

    merged = merge_reviewed_coco(
        capture,
        splits,
        development,
        test,
        development_sha256="c" * 64,
        blind_test_sha256="d" * 64,
    )

    assert [image["source_image_id"] for image in merged["images"]] == ["dev", "test"]
    assert [image["split"] for image in merged["images"]] == ["train", "test"]
    assert [annotation["id"] for annotation in merged["annotations"]] == [1, 2]
    assert [annotation["image_id"] for annotation in merged["annotations"]] == [1, 2]
    assert merged["info"]["blind_test_model_output_permitted"] is False
    assert merged["info"]["ground_truth"] is False


def test_merged_package_is_accepted_by_exact_coco_signoff_builder() -> None:
    capture, splits, development, test = fixture()

    merged = merge_reviewed_coco(capture, splits, development, test)
    signoff = build_signoff_template(capture, merged)

    assert set(signoff["images"]) == {"dev", "test"}
    assert signoff["images"]["dev"]["annotation_count"] == 1
    assert signoff["images"]["test"]["annotation_count"] == 1
    assert all(row["status"] == "pending" for row in signoff["images"].values())


@pytest.mark.parametrize("field,value", [("score", 0.9), ("source_model", "detector")])
def test_merge_rejects_model_fields_in_blind_test(field: str, value: object) -> None:
    capture, splits, development, test = fixture()
    test["annotations"][0][field] = value

    with pytest.raises(ReviewedCocoMergeError, match="model/prelabel fields"):
        merge_reviewed_coco(capture, splits, development, test)


def test_merge_rejects_unreviewed_suggestion_status_in_blind_test() -> None:
    capture, splits, development, test = fixture()
    test["annotations"][0]["review_status"] = "unreviewed_model_suggestion"

    with pytest.raises(ReviewedCocoMergeError, match="model/prelabel fields"):
        merge_reviewed_coco(capture, splits, development, test)


def test_merge_rejects_partition_mismatch() -> None:
    capture, splits, development, test = fixture()
    wrong = deepcopy(development["images"][0])
    wrong["id"] = 10
    wrong["source_image_id"] = "test"
    development["images"].append(wrong)

    with pytest.raises(ReviewedCocoMergeError, match="train/val partition"):
        merge_reviewed_coco(capture, splits, development, test)
