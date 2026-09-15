from __future__ import annotations

import copy

import pytest

from tools.audit_vehicle_capture_metadata_coverage import analyze_capture_metadata
from tools.prepare_vehicle_video import dataset_fingerprint


def _capture(*, groups: int = 10, frames_per_group: int = 100) -> tuple[dict, dict]:
    frames = []
    splits = {}
    conditions = ["backlight", "wet", "leaf_pile", "shadow"]
    for group_index in range(groups):
        group = f"group-{group_index}"
        splits[group] = "test"
        for frame_index in range(frames_per_group):
            frames.append({
                "image_id": f"{group}-{frame_index}",
                "sha256": f"{group_index:02d}{frame_index:04d}".ljust(64, "0"),
                "capture_group": group,
                "capture_session": f"session-{group_index % 3}",
                "capture_route": f"route-{group_index % 3}",
                "camera_id": "front",
                "source_video_sha256": f"video-{group_index}".ljust(64, "0"),
                "split": "unassigned",
                "conditions": conditions,
            })
    capture = {
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_schema": "sanitation-target-capture-fingerprint/2",
        "capture": {"session": "", "route": "", "camera_id": "front", "conditions": []},
        "frames": frames,
    }
    capture["dataset_fingerprint_sha256"] = dataset_fingerprint(frames)
    return capture, splits


def test_canonical_structural_capture_coverage_passes_without_claiming_qualification() -> None:
    capture, splits = _capture()
    report = analyze_capture_metadata(capture, splits)
    assert report["test_metadata_coverage_passed"] is True
    assert all(report["checks"].values())
    assert report["shortfalls"] == []
    assert report["annotation_dependent_gates_not_evaluated"]
    assert report["target_vehicle_qualified"] is False
    assert report["motion_authorized"] is False


def test_one_large_correlated_group_fails_independence_and_condition_group_gates() -> None:
    capture, splits = _capture(groups=1, frames_per_group=1000)
    report = analyze_capture_metadata(capture, splits)
    assert report["checks"]["minimum_test_frames"] is True
    assert report["checks"]["minimum_test_capture_groups"] is False
    assert report["checks"]["minimum_test_sessions"] is False
    assert report["checks"]["condition_wet_minimum_capture_groups"] is False
    assert report["test_metadata_coverage_passed"] is False


def test_capture_fingerprint_tamper_is_rejected() -> None:
    capture, splits = _capture()
    changed = copy.deepcopy(capture)
    changed["frames"][0]["capture_route"] = "changed-after-freeze"
    with pytest.raises(ValueError, match="fingerprint changed"):
        analyze_capture_metadata(changed, splits)


def test_legacy_capture_fingerprint_is_rejected_before_coverage_claims() -> None:
    capture, splits = _capture()
    capture.pop("dataset_fingerprint_schema")
    with pytest.raises(ValueError, match="current /2"):
        analyze_capture_metadata(capture, splits)


def test_group_split_must_cover_exact_groups_and_not_conflict_with_frame() -> None:
    capture, splits = _capture()
    missing = dict(splits)
    missing.pop("group-0")
    with pytest.raises(ValueError, match="coverage differs"):
        analyze_capture_metadata(capture, missing)
    changed = copy.deepcopy(capture)
    changed["frames"][0]["split"] = "train"
    changed["dataset_fingerprint_sha256"] = dataset_fingerprint(changed["frames"])
    with pytest.raises(ValueError, match="conflicts"):
        analyze_capture_metadata(changed, splits)


def test_provenance_cannot_change_within_capture_group() -> None:
    capture, splits = _capture()
    changed = copy.deepcopy(capture)
    changed["frames"][1]["camera_id"] = "rear"
    changed["dataset_fingerprint_sha256"] = dataset_fingerprint(changed["frames"])
    with pytest.raises(ValueError, match="changes within group"):
        analyze_capture_metadata(changed, splits)
