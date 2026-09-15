from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any


SPLITS = ("train", "val", "test")
CAMERA_SEQUENCE = re.compile(r"^(.*?_[A-Z]{2}\d{6})(?:_|$)")


def source_group(image: dict[str, Any]) -> str:
    """Return a conservative pLitter capture sequence, not a random frame."""
    file_name = str(image.get("file_name") or "")
    stem = PurePosixPath(file_name).stem
    match = CAMERA_SEQUENCE.match(stem)
    if match:
        return match.group(1)
    raw = str(image.get("path") or file_name).replace("\\", "/")
    parent = PurePosixPath(raw).parent
    if parent.name.upper() == "FPN":
        parent = parent.parent
    return str(parent)


def source_domain(image: dict[str, Any]) -> str:
    raw = str(image.get("path") or image.get("file_name") or "").replace("\\", "/")
    parts = PurePosixPath(raw).parts
    if "datasets" in parts:
        index = parts.index("datasets")
        if index + 1 < len(parts):
            return parts[index + 1]
    return "unknown"


def assign_groups_stratified(
    groups_by_domain: dict[str, set[str]], train_fraction: float, val_fraction: float,
) -> dict[str, str]:
    """Assign whole sequences while representing each multi-sequence domain."""
    assignment: dict[str, str] = {}
    test_fraction = 1.0 - train_fraction - val_fraction
    for domain, group_set in sorted(groups_by_domain.items()):
        groups = sorted(
            group_set,
            key=lambda value: hashlib.sha256(f"{domain}\0{value}".encode()).hexdigest(),
        )
        count = len(groups)
        if count < 3:
            # A domain with one/two sequences cannot support three independent
            # partitions. Keep it in train and report this limitation.
            for group in groups:
                assignment[group] = "train"
            continue
        val_count = max(1, round(count * val_fraction))
        test_count = max(1, round(count * test_fraction))
        while val_count + test_count >= count:
            if val_count >= test_count and val_count > 1:
                val_count -= 1
            elif test_count > 1:
                test_count -= 1
            else:
                break
        for group in groups[:test_count]:
            assignment[group] = "test"
        for group in groups[test_count:test_count + val_count]:
            assignment[group] = "val"
        for group in groups[test_count + val_count:]:
            assignment[group] = "train"
    return assignment


def polygon_area(values: list[float]) -> float:
    points = list(zip(values[0::2], values[1::2]))
    return abs(sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )) / 2.0


def clean_polygons(
    segmentation: Any, width: int, height: int,
) -> tuple[list[list[float]], int]:
    if not isinstance(segmentation, list) or not segmentation:
        return [], 0
    result: list[list[float]] = []
    clipped = 0
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            continue
        try:
            values = [float(value) for value in polygon]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in values):
            continue
        points: list[tuple[float, float]] = []
        for x, y in zip(values[0::2], values[1::2]):
            bounded = (min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height)))
            # Count changed scalar coordinates, matching the report field name.
            clipped += int(bounded[0] != x) + int(bounded[1] != y)
            if not points or bounded != points[-1]:
                points.append(bounded)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(set(points)) < 3:
            continue
        flattened = [coordinate for point in points for coordinate in point]
        if polygon_area(flattened) <= 0.5:
            continue
        result.append(flattened)
    return result, clipped


def valid_bbox(bbox: Any, width: int, height: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False
    try:
        x, y, box_width, box_height = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return False
    return (
        all(math.isfinite(value) for value in (x, y, box_width, box_height))
        and x >= 0.0 and y >= 0.0 and box_width > 0.0 and box_height > 0.0
        and x + box_width <= width + 1e-6
        and y + box_height <= height + 1e-6
    )


def prepare(
    source_paths: dict[str, Path], output: Path, *,
    train_fraction: float = 0.75, val_fraction: float = 0.15,
) -> dict[str, Any]:
    if train_fraction <= 0.0 or val_fraction <= 0.0 or train_fraction + val_fraction >= 1.0:
        raise ValueError("train/val fractions must be positive and leave a positive test fraction")
    datasets = [json.loads(source_paths[split].read_text(encoding="utf-8")) for split in SPLITS]
    category_lists = [dataset.get("categories") for dataset in datasets]
    if any(categories != category_lists[0] for categories in category_lists[1:]):
        raise ValueError("source category definitions differ across published splits")
    categories = category_lists[0]
    if not isinstance(categories, list) or not categories:
        raise ValueError("source categories must be a non-empty list")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for dataset in datasets:
        images.extend(dataset.get("images", []))
        annotations.extend(dataset.get("annotations", []))
    image_ids = [int(image["id"]) for image in images]
    file_names = [str(image["file_name"]) for image in images]
    annotation_ids = [int(annotation["id"]) for annotation in annotations]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("image IDs overlap across published splits")
    if len(file_names) != len(set(file_names)):
        raise ValueError("image filenames overlap across published splits")
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("annotation IDs overlap across published splits")

    image_by_id = {int(image["id"]): image for image in images}
    cleaned_annotations: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    cleaning_counts: Counter[str] = Counter()
    seen_geometry: set[tuple[int, int, tuple[tuple[float, ...], ...]]] = set()
    for annotation in annotations:
        image = image_by_id.get(int(annotation["image_id"]))
        if image is None:
            rejection_counts["unknown_image"] += 1
            continue
        width, height = int(image["width"]), int(image["height"])
        polygons, clipped = clean_polygons(annotation.get("segmentation"), width, height)
        cleaning_counts["polygon_coordinates_clipped"] += clipped
        if not polygons:
            rejection_counts["invalid_or_missing_polygon"] += 1
            continue
        key = (
            int(annotation["image_id"]), int(annotation["category_id"]),
            tuple(tuple(polygon) for polygon in polygons),
        )
        if key in seen_geometry:
            rejection_counts["exact_duplicate_geometry"] += 1
            continue
        seen_geometry.add(key)
        xs = [x for polygon in polygons for x in polygon[0::2]]
        ys = [y for polygon in polygons for y in polygon[1::2]]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x - min_x <= 0.0 or max_y - min_y <= 0.0:
            rejection_counts["degenerate_clipped_geometry"] += 1
            continue
        cleaned = dict(annotation)
        cleaned["segmentation"] = polygons
        cleaned["bbox"] = [min_x, min_y, max_x - min_x, max_y - min_y]
        cleaned["area"] = sum(polygon_area(polygon) for polygon in polygons)
        cleaned_annotations.append(cleaned)
        cleaning_counts["bbox_and_area_rebuilt"] += 1

    group_for_image = {int(image["id"]): source_group(image) for image in images}
    groups_by_domain: dict[str, set[str]] = defaultdict(set)
    for image in images:
        groups_by_domain[source_domain(image)].add(group_for_image[int(image["id"])])
    assignment = assign_groups_stratified(groups_by_domain, train_fraction, val_fraction)
    images = [
        {**image, "capture_group": group_for_image[int(image["id"])]}
        for image in images
    ]
    images_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for image in images:
        images_by_split[assignment[group_for_image[int(image["id"])]]].append(image)
    ids_by_split = {
        split: {int(image["id"]) for image in split_images}
        for split, split_images in images_by_split.items()
    }
    annotations_by_split = {
        split: [
            annotation for annotation in cleaned_annotations
            if int(annotation["image_id"]) in ids_by_split[split]
        ]
        for split in SPLITS
    }

    output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        payload = {
            "images": sorted(images_by_split[split], key=lambda item: int(item["id"])),
            "categories": categories,
            "annotations": sorted(annotations_by_split[split], key=lambda item: int(item["id"])),
        }
        (output / f"annotations_{split}.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    category_names = {int(category["id"]): str(category["name"]) for category in categories}
    split_report: dict[str, Any] = {}
    for split in SPLITS:
        split_images = images_by_split[split]
        split_annotations = annotations_by_split[split]
        annotated = {int(annotation["image_id"]) for annotation in split_annotations}
        split_report[split] = {
            "images": len(split_images),
            "annotations": len(split_annotations),
            "empty_after_cleaning": len(ids_by_split[split] - annotated),
            "capture_groups": len({group_for_image[int(image["id"])] for image in split_images}),
            "source_domains": dict(sorted(Counter(source_domain(image) for image in split_images).items())),
            "category_counts": dict(sorted(Counter(
                category_names[int(annotation["category_id"])]
                for annotation in split_annotations
            ).items())),
        }
    group_sets = {
        split: {group_for_image[int(image["id"])] for image in images_by_split[split]}
        for split in SPLITS
    }
    report = {
        "schema": "plitterstreet-grouped-coco/1",
        "source_files": {
            split: {
                "path": str(source_paths[split].resolve()),
                "sha256": hashlib.sha256(source_paths[split].read_bytes()).hexdigest(),
            }
            for split in SPLITS
        },
        "source": {
            "images": len(images),
            "annotations": len(annotations),
            "capture_groups": len(assignment),
        },
        "cleaning": {
            "kept_annotations": len(cleaned_annotations),
            "rejected_annotations": sum(rejection_counts.values()),
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "normalization_counts": dict(sorted(cleaning_counts.items())),
            "image_content_hash_check": "pending full images.zip download",
        },
        "assignment": {
            "method": "source-domain-stratified SHA-256 ordering of conservative camera-sequence groups",
            "train_fraction": train_fraction,
            "validation_fraction": val_fraction,
            "test_fraction": 1.0 - train_fraction - val_fraction,
            "split_groups": {split: sorted(group_sets[split]) for split in SPLITS},
            "group_overlap": {
                "train_val": len(group_sets["train"] & group_sets["val"]),
                "train_test": len(group_sets["train"] & group_sets["test"]),
                "val_test": len(group_sets["val"] & group_sets["test"]),
            },
            "domains_with_fewer_than_three_groups": sorted(
                domain for domain, groups in groups_by_domain.items() if len(groups) < 3
            ),
        },
        "splits": split_report,
        "role_policy": {
            "Plastic": "candidate litter; requires traversable-surface gate",
            "Face mask": "candidate litter; requires traversable-surface gate",
            "Pile": "manual capacity/hazard review; do not auto-clean by class alone",
            "Trash bin": "static_obstacle; never litter",
        },
        "training_eligible": False,
        "reason": (
            "Grouped/cleaned annotations are ready, but full image hashes, broader semantic review "
            "and target-surface/capacity labels are still required."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and regroup pLitterStreet COCO polygons by capture sequence"
    )
    parser.add_argument("--annotations-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-fraction", type=float, default=0.75)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()
    source_paths = {
        split: args.annotations_root / f"annotations_{split}.json"
        for split in SPLITS
    }
    report = prepare(
        source_paths, args.output.resolve(),
        train_fraction=args.train_fraction, val_fraction=args.val_fraction,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
