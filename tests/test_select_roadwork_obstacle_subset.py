from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from tools.select_roadwork_obstacle_subset import select_candidates, select_subset


def _dataset(split: str, groups: int, images_per_group: int = 1) -> dict:
    images = []
    annotations = []
    image_id = 1
    annotation_id = 1
    for group_index in range(groups):
        for frame_index in range(images_per_group):
            images.append({
                "id": image_id,
                "file_name": f"{split}_{group_index}_{frame_index}.jpg",
                "width": 100,
                "height": 100,
                "video_info": {"vid_id": f"{split}-{group_index}"},
            })
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
            })
            image_id += 1
            annotation_id += 1
    return {
        "categories": [{"id": 1, "name": "Cone"}],
        "images": images,
        "annotations": annotations,
    }


def _annotation_archive(path: Path, *, train_groups: int, val_groups: int) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "annotations/instances_train_pittsburgh_only.json",
            json.dumps(_dataset("train", train_groups, images_per_group=2)),
        )
        archive.writestr(
            "annotations/instances_val_pittsburgh_only.json",
            json.dumps(_dataset("val", val_groups)),
        )


def test_selection_is_group_unique_and_covers_rare_features() -> None:
    candidates = [
        {
            "filename": "common-a.jpg",
            "group": "a",
            "features": {"class:Cone", "role:static_obstacle"},
            "usable_annotations": 9,
            "stable_tie": 2,
        },
        {
            "filename": "common-b.jpg",
            "group": "b",
            "features": {"class:Cone", "role:static_obstacle"},
            "usable_annotations": 10,
            "stable_tie": 1,
        },
        {
            "filename": "rare.jpg",
            "group": "c",
            "features": {"class:Police Officer", "role:dynamic_obstacle"},
            "usable_annotations": 1,
            "stable_tie": 3,
        },
    ]
    selected, uncovered = select_candidates(candidates, 2)
    assert {item["group"] for item in selected} == {"b", "c"}
    assert uncovered == set()


def test_selection_rejects_more_images_than_atomic_groups() -> None:
    candidates = [
        {"group": "same", "features": {"x"}, "usable_annotations": 1, "stable_tie": 1},
        {"group": "same", "features": {"y"}, "usable_annotations": 1, "stable_tie": 2},
    ]
    try:
        select_candidates(candidates, 2)
    except ValueError as error:
        assert "atomic source groups" in str(error)
    else:
        raise AssertionError("group-unique selection must fail when groups are insufficient")


def test_selection_allows_bounded_extra_training_frames_after_group_coverage() -> None:
    candidates = [
        {
            "filename": "a1.jpg",
            "group": "a",
            "features": {"class:Cone"},
            "usable_annotations": 1,
            "stable_tie": 1,
        },
        {
            "filename": "a2.jpg",
            "group": "a",
            "features": {"size:static_obstacle:small"},
            "usable_annotations": 2,
            "stable_tie": 2,
        },
        {
            "filename": "b1.jpg",
            "group": "b",
            "features": {"class:Worker"},
            "usable_annotations": 1,
            "stable_tie": 3,
        },
    ]
    selected, uncovered = select_candidates(candidates, 3, max_images_per_group=2)
    assert len(selected) == 3
    assert len({item["filename"] for item in selected}) == 3
    assert {item["group"] for item in selected[:2]} == {"a", "b"}
    assert uncovered == set()


def test_selection_rejects_count_above_bounded_group_capacity() -> None:
    candidates = [
        {
            "filename": f"a{index}.jpg",
            "group": "same",
            "features": {"x"},
            "usable_annotations": 1,
            "stable_tie": index,
        }
        for index in range(3)
    ]
    try:
        select_candidates(candidates, 3, max_images_per_group=2)
    except ValueError as error:
        assert "capacity 2" in str(error)
    else:
        raise AssertionError("selection must enforce the per-group image limit")


def test_subset_supports_asymmetric_train_and_validation_counts(tmp_path: Path) -> None:
    archive = tmp_path / "annotations.zip"
    output = tmp_path / "selected"
    _annotation_archive(archive, train_groups=2, val_groups=3)
    report = select_subset(
        archive,
        output,
        train_images=4,
        validation_images=3,
        train_max_images_per_group=2,
    )
    assert report["schema"] == "roadwork-obstacle-subset-selection/2"
    assert report["splits"]["train"]["selected_images"] == 4
    assert report["splits"]["train"]["selected_groups"] == 2
    assert report["splits"]["val"]["selected_images"] == 3
    assert report["splits"]["val"]["selected_groups"] == 3
    assert len((output / "all_members.txt").read_text().splitlines()) == 7


def test_subset_does_not_leave_partial_output_when_second_split_fails(tmp_path: Path) -> None:
    archive = tmp_path / "annotations.zip"
    output = tmp_path / "selected"
    _annotation_archive(archive, train_groups=2, val_groups=1)
    with pytest.raises(ValueError, match="atomic source groups provide capacity"):
        select_subset(
            archive,
            output,
            train_images=4,
            validation_images=2,
            train_max_images_per_group=2,
        )
    assert not output.exists()


def test_subset_can_expand_train_while_freezing_validation_exactly(tmp_path: Path) -> None:
    archive = tmp_path / "annotations.zip"
    _annotation_archive(archive, train_groups=3, val_groups=3)
    baseline_output = tmp_path / "baseline"
    baseline = select_subset(
        archive,
        baseline_output,
        train_images=3,
        validation_images=3,
    )
    expanded = select_subset(
        archive,
        tmp_path / "expanded",
        train_images=6,
        validation_images=3,
        train_max_images_per_group=2,
        frozen_validation_selection=baseline_output / "selection_report.json",
        seed=999,
    )
    baseline_val = baseline["splits"]["val"]["records"]
    expanded_val = expanded["splits"]["val"]["records"]
    assert [item["filename"] for item in expanded_val] == [
        item["filename"] for item in baseline_val
    ]
    assert [item["image_id"] for item in expanded_val] == [
        item["image_id"] for item in baseline_val
    ]
    assert expanded["frozen_validation_selection_sha256"]


def test_frozen_validation_rejects_annotation_archive_drift(tmp_path: Path) -> None:
    archive = tmp_path / "annotations.zip"
    _annotation_archive(archive, train_groups=2, val_groups=2)
    baseline_output = tmp_path / "baseline"
    select_subset(
        archive,
        baseline_output,
        train_images=2,
        validation_images=2,
    )
    frozen_path = baseline_output / "selection_report.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen["annotation_archive_sha256"] = "0" * 64
    frozen_path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="annotation archive hash"):
        select_subset(
            archive,
            tmp_path / "expanded",
            train_images=4,
            validation_images=2,
            train_max_images_per_group=2,
            frozen_validation_selection=frozen_path,
        )
    assert not (tmp_path / "expanded").exists()
