from __future__ import annotations

import copy
import hashlib
import random

import pytest

from tools.plan_vehicle_capture_splits import plan_capture_splits
from tools.prepare_vehicle_video import dataset_fingerprint


def _capture(groups: int, frames_per_group: int = 100) -> dict:
    conditions = ["backlight", "wet", "leaf_pile", "shadow"]
    frames = []
    for group_index in range(groups):
        group = f"video-{group_index:02d}"
        for frame_index in range(frames_per_group):
            frames.append({
                "image_id": f"{group}-{frame_index:03d}",
                "sha256": f"{group_index:02d}{frame_index:04d}".ljust(64, "0"),
                "capture_group": group,
                "capture_session": f"session-{group_index % 4}",
                "capture_route": f"route-{group_index % 4}",
                "camera_id": "front",
                "source_video_sha256": hashlib.sha256(
                    f"source-{group_index}".encode("utf-8")
                ).hexdigest(),
                "split": "unassigned",
                "conditions": conditions,
            })
    capture = {
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_schema": "sanitation-target-capture-fingerprint/2",
        "capture": {"conditions": []},
        "frames": frames,
    }
    capture["dataset_fingerprint_sha256"] = dataset_fingerprint(frames)
    return capture


def test_feasible_proposal_is_group_atomic_audited_and_never_qualified() -> None:
    capture = _capture(16)
    report = plan_capture_splits(capture)
    assert report["proposal_ready_for_human_review"] is True
    splits = report["group_splits"]
    assert splits is not None and set(splits.values()) == {"train", "val", "test"}
    assert sum(value == "test" for value in splits.values()) == 10
    assert sum(value == "val" for value in splits.values()) == 3
    assert sum(value == "train" for value in splits.values()) == 3
    assert report["canonical_test_metadata_audit"]["test_metadata_coverage_passed"] is True
    assert report["policy"]["proposal_is_frozen_split"] is False
    assert report["target_vehicle_qualified"] is False
    assert report["motion_authorized"] is False


def test_proposal_is_deterministic_when_frame_order_changes() -> None:
    capture = _capture(16)
    changed = copy.deepcopy(capture)
    random.Random(17).shuffle(changed["frames"])
    changed["dataset_fingerprint_sha256"] = dataset_fingerprint(changed["frames"])
    first = plan_capture_splits(capture, seed="fixed")
    second = plan_capture_splits(changed, seed="fixed")
    assert first["group_splits"] == second["group_splits"]


def test_disjoint_condition_groups_are_all_kept_in_sealed_test_proposal() -> None:
    capture = _capture(18)
    conditions = ["backlight", "wet", "leaf_pile", "shadow"]
    for frame in capture["frames"]:
        group_index = int(frame["capture_group"].split("-")[1])
        frame["conditions"] = (
            [conditions[group_index % len(conditions)]] if group_index < 12 else ["day"]
        )
    capture["dataset_fingerprint_sha256"] = dataset_fingerprint(capture["frames"])
    report = plan_capture_splits(capture)
    assert report["proposal_ready_for_human_review"] is True
    assert report["selection"]["test"]["capture_groups"] == 12
    for condition in conditions:
        assert report["selection"]["test"]["conditions"][condition] == {
            "frames": 300,
            "capture_groups": 3,
        }


def test_insufficient_capture_writes_no_split_and_reports_upper_bound_deficits() -> None:
    report = plan_capture_splits(_capture(2, frames_per_group=1))
    assert report["proposal_ready_for_human_review"] is False
    assert report["group_splits"] is None
    maximal = report["maximal_all_groups_as_test_diagnostic"]
    assert maximal["canonical_test_coverage_possible_without_reservations"] is False
    assert maximal["deficits"]["frames"] == 998
    assert maximal["deficits"]["capture_groups"] == 8
    assert report["target_vehicle_qualified"] is False


def test_existing_embedded_split_is_not_silently_replaced() -> None:
    capture = _capture(16)
    capture["frames"][0]["split"] = "test"
    capture["dataset_fingerprint_sha256"] = dataset_fingerprint(capture["frames"])
    with pytest.raises(ValueError, match="refusing to replace"):
        plan_capture_splits(capture)


def test_tampered_fingerprint_and_group_provenance_are_rejected() -> None:
    capture = _capture(16)
    capture["frames"][0]["capture_route"] = "changed"
    with pytest.raises(ValueError, match="fingerprint changed"):
        plan_capture_splits(capture)
    changed = _capture(16)
    changed["frames"][0]["capture_route"] = "changed"
    changed["dataset_fingerprint_sha256"] = dataset_fingerprint(changed["frames"])
    with pytest.raises(ValueError, match="provenance changes"):
        plan_capture_splits(changed)


def test_duplicate_image_or_video_source_cannot_cross_groups() -> None:
    duplicate_image = _capture(16)
    duplicate_image["frames"][100]["sha256"] = duplicate_image["frames"][0]["sha256"]
    duplicate_image["dataset_fingerprint_sha256"] = dataset_fingerprint(
        duplicate_image["frames"]
    )
    with pytest.raises(ValueError, match="duplicate image content"):
        plan_capture_splits(duplicate_image)

    duplicate_video = _capture(16)
    for frame in duplicate_video["frames"]:
        if frame["capture_group"] == "video-01":
            frame["source_video_sha256"] = duplicate_video["frames"][0][
                "source_video_sha256"
            ]
    duplicate_video["dataset_fingerprint_sha256"] = dataset_fingerprint(
        duplicate_video["frames"]
    )
    with pytest.raises(ValueError, match="multiple capture groups"):
        plan_capture_splits(duplicate_video)


def test_invalid_policy_parameters_fail_closed() -> None:
    capture = _capture(16)
    with pytest.raises(ValueError, match="validation_fraction"):
        plan_capture_splits(capture, validation_fraction=0.5)
    with pytest.raises(ValueError, match="positive"):
        plan_capture_splits(capture, minimum_train_groups=0)
    with pytest.raises(ValueError, match="seed"):
        plan_capture_splits(capture, seed=" ")
