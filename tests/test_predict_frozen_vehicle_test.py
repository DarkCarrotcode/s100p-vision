from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.predict_frozen_vehicle_test import load_thresholds, select_frozen_frames


def test_select_frozen_frames_preserves_sealed_order_without_opening_truth(tmp_path: Path) -> None:
    capture = {
        "dataset_fingerprint_sha256": "abc",
        "frames": [
            {"image_id": "a", "image": "a.png", "sha256": "ha"},
            {"image_id": "b", "image": "b.png", "sha256": "hb"},
        ],
    }
    frozen = {
        "dataset_fingerprint_sha256": "abc",
        "frames": [
            {"image_id": "b", "image_sha256": "hb"},
            {"image_id": "a", "image_sha256": "ha"},
        ],
    }
    selected = select_frozen_frames(capture, frozen, tmp_path, verify_files=False)
    assert [row["image_id"] for row in selected] == ["b", "a"]


def test_select_frozen_frames_rejects_hash_change(tmp_path: Path) -> None:
    capture = {"dataset_fingerprint_sha256": "abc", "frames": [{"image_id": "a", "image": "a.png", "sha256": "ha"}]}
    frozen = {"dataset_fingerprint_sha256": "abc", "frames": [{"image_id": "a", "image_sha256": "changed"}]}
    with pytest.raises(ValueError, match="hash differs"):
        select_frozen_frames(capture, frozen, tmp_path, verify_files=False)


def test_thresholds_must_be_validation_frozen(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({
        "schema": "sanitation-frozen-thresholds/1",
        "selection_split": "test",
        "classes": {"litter": 0.1, "leaf": 0.1, "static_obstacle": 0.2, "dynamic_obstacle": 0.2},
        "constraints_met": {
            "litter": True,
            "leaf": True,
            "static_obstacle": True,
            "dynamic_obstacle": True,
        },
        "validation_frames": 10,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="selection_split=val"):
        load_thresholds(path)


def _valid_threshold_payload() -> dict:
    return {
        "schema": "sanitation-frozen-thresholds/1",
        "selection_split": "val",
        "classes": {
            "litter": 0.1,
            "leaf": 0.1,
            "static_obstacle": 0.2,
            "dynamic_obstacle": 0.2,
        },
        "constraints_met": {
            "litter": True,
            "leaf": True,
            "static_obstacle": True,
            "dynamic_obstacle": True,
        },
        "validation_frames": 10,
    }


def test_thresholds_require_all_validation_recall_constraints(tmp_path: Path) -> None:
    payload = _valid_threshold_payload()
    payload["constraints_met"]["dynamic_obstacle"] = False
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dynamic_obstacle"):
        load_thresholds(path)


def test_thresholds_accept_complete_satisfied_validation_constraints(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(_valid_threshold_payload()), encoding="utf-8")
    _, thresholds = load_thresholds(path)
    assert thresholds["leaf"] == 0.1


def test_thresholds_require_positive_validation_frame_count(tmp_path: Path) -> None:
    payload = _valid_threshold_payload()
    payload["validation_frames"] = 0
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="positive validation frame count"):
        load_thresholds(path)
