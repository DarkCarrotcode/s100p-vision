from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path, PurePosixPath


def capture_group(image: dict) -> str:
    """Use the source path's parent as a conservative video/capture group."""
    explicit = image.get("capture_group")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    raw_path = str(image.get("path") or image.get("file_name") or "").replace("\\", "/")
    if not raw_path:
        raise ValueError("COCO image is missing path and file_name")
    return str(PurePosixPath(raw_path).parent)


def audit_coco_splits(split_files: dict[str, Path]) -> dict:
    datasets = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in split_files.items()
    }
    summaries: dict[str, dict] = {}
    filenames: dict[str, set[str]] = {}
    image_ids_by_split: dict[str, set[int]] = {}
    groups: dict[str, set[str]] = {}
    for split, dataset in datasets.items():
        images = dataset.get("images", [])
        annotations = dataset.get("annotations", [])
        categories = {int(item["id"]): str(item["name"]) for item in dataset.get("categories", [])}
        image_id_list = [int(item["id"]) for item in images]
        image_ids = set(image_id_list)
        image_ids_by_split[split] = image_ids
        image_by_id = {int(item["id"]): item for item in images}
        annotated_ids = {int(item["image_id"]) for item in annotations}
        unknown_image_ids = sorted(annotated_ids - image_ids)
        if unknown_image_ids:
            raise ValueError(f"{split} annotations reference unknown image ids: {unknown_image_ids[:10]}")
        unknown_category_ids = sorted({int(item["category_id"]) for item in annotations} - set(categories))
        if unknown_category_ids:
            raise ValueError(f"{split} annotations reference unknown categories: {unknown_category_ids}")
        split_filenames = [str(item["file_name"]) for item in images]
        filenames[split] = set(split_filenames)
        groups[split] = {capture_group(item) for item in images}
        category_counts = Counter(categories[int(item["category_id"])] for item in annotations)
        annotation_id_list = [int(item["id"]) for item in annotations]
        invalid_bbox_ids: list[int] = []
        out_of_bounds_bbox_ids: list[int] = []
        bbox_area_mismatches: list[int] = []
        non_bbox_without_segmentation_ids: list[int] = []
        segmentation_count = 0
        exact_box_groups: dict[tuple[int, int, tuple[float, ...]], list[int]] = defaultdict(list)
        areas: list[float] = []
        for item in annotations:
            annotation_id = int(item["id"])
            raw_bbox = item.get("bbox")
            if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
                invalid_bbox_ids.append(annotation_id)
                continue
            try:
                bbox = tuple(float(value) for value in raw_bbox)
            except (TypeError, ValueError):
                invalid_bbox_ids.append(annotation_id)
                continue
            x, y, width, height = bbox
            if not all(math.isfinite(value) for value in bbox) or width <= 0. or height <= 0:
                invalid_bbox_ids.append(annotation_id)
                continue
            bbox_area = width * height
            areas.append(bbox_area)
            image = image_by_id[int(item["image_id"])]
            image_width = image.get("width")
            image_height = image.get("height")
            if (
                isinstance(image_width, (int, float))
                and isinstance(image_height, (int, float))
                and (x < 0. or y < 0.0 or x + width > float(image_width) + 1e-6
                 or y + height > float(image_height) + 1e-6)
            ):
                out_of_bounds_bbox_ids.append(annotation_id)
            declared_area = item.get("area")
            segmentation = item.get("segmentation")
            has_segmentation = bool(segmentation)
            segmentation_count += int(has_segmentation)
            if item.get("isbbox") is False and not has_segmentation:
                non_bbox_without_segmentation_ids.append(annotation_id)
            # In COCO, area may describe a polygon/mask rather than bbox area.
            # Compare only records explicitly declared as bbox annotations.
            if (
                item.get("isbbox") is True
                and isinstance(declared_area, (int, float))
                and math.isfinite(float(declared_area))
            ):
                if abs(float(declared_area) - bbox_area) > max(1e-6, bbox_area * 1e-6):
                    bbox_area_mismatches.append(annotation_id)
            exact_box_groups[
                (int(item["image_id"]), int(item["category_id"]), bbox)
            ].append(annotation_id)
        areas.sort()
        duplicate_boxes = [ids for ids in exact_box_groups.values() if len(ids) > 1]
        integrity = {
            "duplicate_image_ids": len(image_id_list) - len(image_ids),
            "duplicate_annotation_ids": len(annotation_id_list) - len(set(annotation_id_list)),
            "invalid_bbox_count": len(invalid_bbox_ids),
            "invalid_bbox_examples": invalid_bbox_ids[:20],
            "out_of_bounds_bbox_count": len(out_of_bounds_bbox_ids),
            "out_of_bounds_bbox_examples": out_of_bounds_bbox_ids[:20],
            "bbox_area_mismatch_count": len(bbox_area_mismatches),
            "bbox_area_mismatch_examples": bbox_area_mismatches[:20],
            "annotations_with_segmentation": segmentation_count,
            "declared_non_bbox_without_segmentation_count": len(
                non_bbox_without_segmentation_ids
            ),
            "declared_non_bbox_without_segmentation_examples": (
                non_bbox_without_segmentation_ids[:20]
            ),
            "exact_duplicate_box_groups": len(duplicate_boxes),
            "exact_duplicate_box_annotations": sum(len(ids) - 1 for ids in duplicate_boxes),
            "exact_duplicate_box_examples": duplicate_boxes[:20],
        }
        integrity["valid_for_detection"] = all(
            integrity[key] == 0
            for key in (
                "duplicate_image_ids", "duplicate_annotation_ids", "invalid_bbox_count",
                "out_of_bounds_bbox_count", "exact_duplicate_box_groups",
            )
        )
        integrity["valid_for_segmentation"] = (
            integrity["valid_for_detection"]
            and segmentation_count == len(annotations)
        )
        integrity["valid"] = integrity["valid_for_detection"]
        summaries[split] = {
            "images": len(images),
            "unique_filenames": len(filenames[split]),
            "annotations": len(annotations),
            "empty_images": len(image_ids - annotated_ids),
            "capture_groups": len(groups[split]),
            "category_counts": dict(sorted(category_counts.items())),
            "median_bbox_area_px2": areas[len(areas) // 2] if areas else None,
            "integrity": integrity,
        }
    split_names = list(split_files)
    filename_overlap: dict[str, int] = {}
    image_id_overlap: dict[str, int] = {}
    capture_group_overlap: dict[str, dict] = {}
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            key = f"{left}/{right}"
            filename_overlap[key] = len(filenames[left] & filenames[right])
            image_id_overlap[key] = len(image_ids_by_split[left] & image_ids_by_split[right])
            shared_groups = sorted(groups[left] & groups[right])
            capture_group_overlap[key] = {
                "count": len(shared_groups),
                "examples": shared_groups[:20],
            }
    return {
        "splits": summaries,
        "filename_overlap": filename_overlap,
        "image_id_overlap": image_id_overlap,
        "capture_group_overlap": capture_group_overlap,
        "warning": (
            "Zero filename overlap does not prove independent splits. Non-zero capture-group overlap "
            "means frames from the same source directory or video may cross splits; rebuild by group "
            "before using the metrics for acceptance."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit COCO split integrity and capture-group leakage")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit_coco_splits({"train": args.train, "val": args.val, "test": args.test})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
