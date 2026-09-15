from __future__ import annotations

import json
from pathlib import Path

from tools.prepare_plitterstreet_grouped_coco import (
    clean_polygons,
    polygon_area,
    prepare,
    source_group,
)


def test_source_group_collapses_frames_and_fpn_variants() -> None:
    first = {
        "file_name": "Rangsit_2021_GX054613_311.jpg",
        "path": "/datasets/Rangsit_2021/GX054613/Rangsit_2021_GX054613_311.jpg",
    }
    second = {
        "file_name": "Rangsit_2021_GX054613_312.jpg",
        "path": "/datasets/Rangsit_2021/GX054613/FPN/Rangsit_2021_GX054613_312.jpg",
    }
    assert source_group(first) == "Rangsit_2021_GX054613"
    assert source_group(second) == source_group(first)


def test_clean_polygons_clips_partial_geometry_and_recomputes_area() -> None:
    polygons, clipped = clean_polygons(
        [[-1, 1, 5, 1, 5, 5, -1, 5]], width=10, height=10,
    )
    assert clipped == 2
    assert polygons == [[0.0, 1.0, 5.0, 1.0, 5.0, 5.0, 0.0, 5.0]]
    assert polygon_area(polygons[0]) == 20.0


def test_clean_polygons_rejects_geometry_collapsed_by_clipping() -> None:
    polygons, clipped = clean_polygons(
        [[21, 1, 25, 1, 25, 5, 21, 5]], width=20, height=10,
    )
    assert clipped == 4
    assert polygons == []


def test_prepare_cleans_and_keeps_capture_groups_atomic(tmp_path: Path) -> None:
    source_paths = {}
    image_id = 1
    annotation_id = 1
    for split_index, split in enumerate(("train", "val", "test")):
        images = []
        annotations = []
        for group_index in range(4):
            group = f"Site{split_index}_2021_GX{group_index:06d}"
            for frame in range(2):
                images.append({
                    "id": image_id,
                    "file_name": f"{group}_{frame}.jpg",
                    "path": f"/datasets/Site{split_index}_2021/{group}/{group}_{frame}.jpg",
                    "width": 20,
                    "height": 10,
                })
                annotations.append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [1, 1, 4, 4],
                    "segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]],
                })
                annotation_id += 1
                image_id += 1
        if split == "train":
            bad_image_id = images[0]["id"]
            annotations.append({
                "id": annotation_id,
                "image_id": bad_image_id,
                "category_id": 1,
                "bbox": [21, 1, 4, 4],
                "segmentation": [[21, 1, 25, 1, 25, 5, 21, 5]],
            })
            annotation_id += 1
            annotations.append({**annotations[0], "id": annotation_id})
            annotation_id += 1
        payload = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "Plastic"}],
        }
        path = tmp_path / f"{split}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        source_paths[split] = path

    output = tmp_path / "prepared"
    report = prepare(source_paths, output, train_fraction=0.6, val_fraction=0.2)
    assert report["assignment"]["group_overlap"] == {
        "train_val": 0, "train_test": 0, "val_test": 0,
    }
    assert report["cleaning"]["rejection_counts"] == {
        "exact_duplicate_geometry": 1,
        "invalid_or_missing_polygon": 1,
    }
    observed_groups = {}
    for split in ("train", "val", "test"):
        dataset = json.loads((output / f"annotations_{split}.json").read_text())
        for image in dataset["images"]:
            group = source_group(image)
            assert group not in observed_groups or observed_groups[group] == split
            observed_groups[group] = split
