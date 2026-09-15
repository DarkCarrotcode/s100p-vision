from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tools.create_review_signoff import build_signoff_template
from tools.finalize_vehicle_dataset import DatasetValidationError, build_split_coco, validate_release_inputs


def inputs(root: Path):
    image = root / "frame.jpg"
    image.write_bytes(b"frame")
    digest = hashlib.sha256(b"frame").hexdigest()
    capture = {"dataset_fingerprint_sha256": "fp", "frames": [{"image_id": "a", "image": "frame.jpg", "capture_group": "g", "width": 10, "height": 10, "sha256": digest}]}
    coco = {
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(("litter", "leaf", "static_obstacle", "dynamic_obstacle"))],
        "images": [{"id": 1, "source_image_id": "a"}],
        "annotations": [{
            "id": 1,
            "image_id": 1,
            "category_id": 2,
            "segmentation": [[1, 1, 8, 1, 8, 8, 1, 8]],
            "score": 0.42,
            "source_model": "prelabel",
        }],
    }
    signoff = build_signoff_template(capture, coco)
    signoff["images"]["a"].update(
        {"status": "approved", "reviewer": "reviewer-1", "reviewed_utc": "2026-09-04T10:00:00+08:00"}
    )
    return capture, coco, signoff


def test_valid_release_builds_normalized_polygon(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    result = validate_release_inputs(capture, coco, signoff, {"g": "test"}, tmp_path)
    assert result["split_counts"]["test"] == 1
    assert result["rows_by_source"]["a"][0].startswith("1 0.1000000")


def test_unreviewed_frame_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    signoff["images"]["a"]["status"] = "pending"
    with pytest.raises(DatasetValidationError, match="not explicitly approved"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_legacy_unbound_signoff_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    signoff["schema"] = "sanitation-review-signoff/1"
    with pytest.raises(DatasetValidationError, match="review signoff schema"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_changed_image_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    (tmp_path / "frame.jpg").write_bytes(b"changed")
    with pytest.raises(DatasetValidationError, match="SHA-256 changed"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_box_only_annotation_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    coco["annotations"][0]["segmentation"] = []
    with pytest.raises(DatasetValidationError, match="no segmentation polygon"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_missing_group_assignment_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    with pytest.raises(DatasetValidationError, match="no split assignment"):
        validate_release_inputs(capture, coco, signoff, {}, tmp_path)


def test_identical_image_cannot_cross_splits(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    capture["frames"].append({**capture["frames"][0], "image_id": "b", "capture_group": "h"})
    coco["images"].append({"id": 2, "source_image_id": "b"})
    signoff = build_signoff_template(capture, coco)
    for source in ("a", "b"):
        signoff["images"][source].update(
            {"status": "approved", "reviewer": f"reviewer-{source}", "reviewed_utc": "2026-09-04T10:00:00Z"}
        )
    signoff["images"]["b"]["empty_confirmed"] = True
    with pytest.raises(DatasetValidationError, match="identical image hashes cross splits"):
        validate_release_inputs(capture, coco, signoff, {"g": "train", "h": "test"}, tmp_path)


def test_annotation_edit_after_signoff_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    coco["annotations"][0]["segmentation"][0][0] = 2
    with pytest.raises(DatasetValidationError, match="not bound to this exact reviewed COCO"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_incorrect_per_frame_annotation_count_is_rejected(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    signoff["images"]["a"]["annotation_count"] = 0
    with pytest.raises(DatasetValidationError, match="annotation_count does not match"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_empty_frame_requires_explicit_negative_confirmation(tmp_path: Path) -> None:
    capture, coco, _ = inputs(tmp_path)
    coco["annotations"] = []
    signoff = build_signoff_template(capture, coco)
    signoff["images"]["a"].update(
        {"status": "approved", "reviewer": "reviewer-1", "reviewed_utc": "2026-09-04T10:00:00Z"}
    )
    with pytest.raises(DatasetValidationError, match="empty_confirmed=true"):
        validate_release_inputs(capture, coco, signoff, {"g": "test"}, tmp_path)
    signoff["images"]["a"]["empty_confirmed"] = True
    checked = validate_release_inputs(capture, coco, signoff, {"g": "test"}, tmp_path)
    assert checked["empty_counts"]["test"] == 1


@pytest.mark.parametrize(
    ("polygon", "message"),
    [
        ([-1, 1, 8, 1, 8, 8], "outside"),
        ([1, 1, float("nan"), 1, 8, 8], "non-finite"),
        ([1, 1, 2, 2, 3, 3], "area is below"),
        ([1, 1, 8, 8, 1, 8, 8, 1], "self-intersects"),
    ],
)
def test_invalid_polygon_geometry_is_rejected(
    tmp_path: Path,
    polygon: list[float],
    message: str,
) -> None:
    capture, coco, signoff = inputs(tmp_path)
    coco["annotations"][0]["segmentation"] = [polygon]
    with pytest.raises(DatasetValidationError, match=message):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_duplicate_annotation_id_is_rejected(tmp_path: Path) -> None:
    capture, coco, _ = inputs(tmp_path)
    coco["annotations"].append({**coco["annotations"][0]})
    signoff = build_signoff_template(capture, coco)
    signoff["images"]["a"].update(
        {"status": "approved", "reviewer": "reviewer-1", "reviewed_utc": "2026-09-04T10:00:00Z"}
    )
    with pytest.raises(DatasetValidationError, match="duplicate COCO annotation id"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


@pytest.mark.parametrize("distance", [-1, float("inf"), "unknown"])
def test_invalid_distance_is_rejected(tmp_path: Path, distance: object) -> None:
    capture, coco, signoff = inputs(tmp_path)
    coco["annotations"][0]["distance_m"] = distance
    with pytest.raises(DatasetValidationError, match="invalid distance_m"):
        validate_release_inputs(capture, coco, signoff, {"g": "train"}, tmp_path)


def test_split_coco_seals_validation_and_test_truth_separately(tmp_path: Path) -> None:
    capture, coco, signoff = inputs(tmp_path)
    checked = validate_release_inputs(capture, coco, signoff, {"g": "test"}, tmp_path)
    test = build_split_coco(checked["normalized_coco"], checked["frames"], {"g": "test"}, "test", "fp")
    validation = build_split_coco(checked["normalized_coco"], checked["frames"], {"g": "test"}, "val", "fp")
    assert [row["source_image_id"] for row in test["images"]] == ["a"]
    assert test["images"][0]["width"] == 10
    assert len(test["annotations"]) == 1
    assert test["annotations"][0]["bbox"] == [1.0, 1.0, 7.0, 7.0]
    assert test["annotations"][0]["area"] == 49.0
    assert "score" not in test["annotations"][0]
    assert validation["images"] == []
    assert validation["annotations"] == []
