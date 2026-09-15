from __future__ import annotations

import pytest

from tools.preannotate_vehicle_frames import (
    apply_temporal_dropout_priorities,
    blind_test_coco,
    model_input_short_side_px,
    polygon_area,
    resolve_frame_splits,
    review_priority,
    review_risk_score,
)
from tools.vehicle_annotation_contract import validate_manifest_images


def _entry(label: str, score: float, threshold: float, bbox=(0.0, 0.0, 10.0, 10.0)):
    return {"label": label, "score": score, "threshold": threshold, "bbox": bbox}


def test_polygon_area() -> None:
    assert polygon_area(((0, 0), (4, 0), (4, 3), (0, 3))) == pytest.approx(12.0)


def test_negative_is_kept_for_human_review() -> None:
    priority, reasons = review_priority([])
    assert priority >= 55
    assert "hard_negative_candidate" in reasons


def test_leaf_search_miss_is_high_priority() -> None:
    priority, reasons = review_priority([_entry("leaf", 0.5, 0.03)])
    assert priority >= 95
    assert "leaf_without_search_detection" in reasons


def test_litter_obstacle_overlap_is_safety_ambiguity() -> None:
    priority, reasons = review_priority(
        [_entry("litter", 0.8, 0.11), _entry("static_obstacle", 0.7, 0.2)]
    )
    assert priority >= 98
    assert "litter_obstacle_ambiguity" in reasons


def test_threshold_margin_gets_top_review_priority() -> None:
    priority, reasons = review_priority([_entry("litter", 0.14, 0.11)], uncertainty_margin=0.05)
    assert priority == 100
    assert "near_model_threshold" in reasons


def test_letterboxed_small_target_is_prioritized_by_model_input_pixels() -> None:
    short_side = model_input_short_side_px(
        (100.0, 50.0, 130.0, 65.0),
        image_width=1920,
        image_height=1080,
        input_width=640,
        input_height=640,
    )
    assert short_side == pytest.approx(5.0)
    entry = _entry("static_obstacle", 0.8, 0.2)
    entry["model_input_short_side_px"] = short_side
    priority, reasons = review_priority([entry])
    assert priority >= 99
    assert "tiny_target_le_6_model_input_px" in reasons


def test_temporal_one_frame_dropout_prioritizes_middle_frame() -> None:
    rows = [
        {
            "priority": 65,
            "source_image_id": name,
            "capture_group": "route-a",
            "split": "train",
            "timestamp_s": timestamp,
            "reasons": "representative_positive" if name != "b" else "hard_negative_candidate",
        }
        for name, timestamp in (("a", 0.0), ("b", 0.5), ("c", 1.0))
    ]
    entries = {
        "a": [_entry("static_obstacle", 0.8, 0.2)],
        "b": [],
        "c": [_entry("static_obstacle", 0.7, 0.2)],
    }
    assert apply_temporal_dropout_priorities(
        rows, entries, maximum_neighbor_gap_s=1.0
    ) == 1
    assert rows[1]["priority"] == 97
    assert "temporal_one_frame_dropout:static_obstacle" in rows[1]["reasons"]


def test_temporal_review_rejects_test_frames_and_respects_gap() -> None:
    rows = [
        {
            "priority": 55,
            "source_image_id": name,
            "capture_group": "route-a",
            "split": "train",
            "timestamp_s": timestamp,
            "reasons": "hard_negative_candidate",
        }
        for name, timestamp in (("a", 0.0), ("b", 5.0), ("c", 5.5))
    ]
    entries = {
        "a": [_entry("leaf", 0.5, 0.03)],
        "b": [],
        "c": [_entry("leaf", 0.4, 0.03)],
    }
    assert apply_temporal_dropout_priorities(
        rows, entries, maximum_neighbor_gap_s=1.0
    ) == 0
    rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="test frames"):
        apply_temporal_dropout_priorities(rows, entries, maximum_neighbor_gap_s=1.0)


def test_risk_score_breaks_priority_ties_toward_tiny_temporal_safety_review() -> None:
    ordinary = review_risk_score("near_model_threshold;representative_positive")
    tiny = review_risk_score("near_model_threshold;tiny_target_le_6_model_input_px")
    temporal = review_risk_score(
        "near_model_threshold;temporal_one_frame_dropout:static_obstacle"
    )
    ambiguous = review_risk_score("near_model_threshold;litter_obstacle_ambiguity")
    assert ordinary < tiny < temporal < ambiguous


def test_external_group_split_prevents_future_test_preannotation() -> None:
    manifest = {
        "frames": [
            {"image_id": "a", "capture_group": "route-a", "split": "unassigned"},
            {"image_id": "b", "capture_group": "route-b", "split": "unassigned"},
        ]
    }
    resolved = resolve_frame_splits(manifest, {"route-a": "val", "route-b": "test"})
    assert resolved == {"a": "val", "b": "test"}


def test_external_group_split_must_cover_every_capture_group() -> None:
    manifest = {"frames": [{"image_id": "a", "capture_group": "route-a"}]}
    with pytest.raises(ValueError, match="no split assignment"):
        resolve_frame_splits(manifest, {})


def test_blind_test_package_contains_only_test_images_and_no_model_output() -> None:
    manifest = {
        "dataset_fingerprint_sha256": "f" * 64,
        "frames": [
            {
                "image_id": "train-a",
                "image": "frames/train.jpg",
                "width": 1920,
                "height": 1080,
                "capture_group": "route-train",
                "sha256": "a" * 64,
                "timestamp_s": 1.0,
            },
            {
                "image_id": "test-a",
                "image": "frames/test.jpg",
                "width": 1920,
                "height": 1080,
                "capture_group": "route-test",
                "sha256": "b" * 64,
                "timestamp_s": 2.0,
            },
        ],
    }

    package = blind_test_coco(
        manifest, {"train-a": "train", "test-a": "test"}
    )

    assert [image["source_image_id"] for image in package["images"]] == ["test-a"]
    assert package["annotations"] == []
    assert package["info"]["model_inference_run"] is False
    assert package["info"]["model_output_embedded"] is False
    assert package["info"]["ground_truth"] is False


def test_selected_partition_images_are_path_and_hash_checked(tmp_path) -> None:
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    image = frame_dir / "test.jpg"
    image.write_bytes(b"frozen-test-bytes")
    import hashlib

    manifest = {
        "frames": [
            {
                "image_id": "test-a",
                "image": "frames/test.jpg",
                "capture_group": "route-test",
                "sha256": hashlib.sha256(b"frozen-test-bytes").hexdigest(),
            }
        ]
    }
    verified = validate_manifest_images(
        manifest,
        tmp_path,
        {"test-a": "test"},
        include_splits={"test"},
    )
    assert verified == {"test-a": image.resolve()}

    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash changed"):
        validate_manifest_images(
            manifest,
            tmp_path,
            {"test-a": "test"},
            include_splits={"test"},
        )
