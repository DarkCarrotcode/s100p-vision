from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np


GPS_TRAIN_MEMBER = "annotations/instances_train_gps_split.json"
GPS_VAL_MEMBER = "annotations/instances_val_gps_split.json"

STATIC_OBSTACLE_CLASSES = frozenset({
    "Cone",
    "Fence",
    "Drum",
    "Barricade",
    "Barrier",
    "Vertical Panel",
    "Tubular Marker",
    "Arrow Board",
    "Work Equipment",
    "Temporary Traffic Control Message Board",
    "Temporary Traffic Control Sign",
})
DYNAMIC_OBSTACLE_CLASSES = frozenset({
    "Police Officer",
    "Police Vehicle",
    "Work Vehicle",
    "Worker",
})
IGNORED_CLASSES = frozenset({"Bike Lane", "Other Roadwork Objects"})
EXPECTED_CLASSES = STATIC_OBSTACLE_CLASSES | DYNAMIC_OBSTACLE_CLASSES | IGNORED_CLASSES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_member(archive: zipfile.ZipFile, member: str) -> dict:
    try:
        with archive.open(member) as stream:
            value = json.load(stream)
    except KeyError as error:
        raise ValueError(f"ROADWork archive is missing {member!r}") from error
    if not isinstance(value, dict):
        raise ValueError(f"ROADWork member root must be an object: {member}")
    return value


def _video_id(image: dict) -> str:
    info = image.get("video_info")
    if isinstance(info, dict) and str(info.get("vid_id", "")).strip():
        return str(info["vid_id"]).strip()
    return ""


def _sequence_id(image: dict) -> str:
    info = image.get("video_info")
    video = _video_id(image)
    if isinstance(info, dict) and video and str(info.get("seq_id", "")).strip():
        return f"{video}/{str(info['seq_id']).strip()}"
    return ""


def _valid_segmentation(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value.get("counts")) and isinstance(value.get("size"), list)
    if not isinstance(value, list) or not value:
        return False
    for polygon in value:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            return False
        try:
            coordinates = [float(item) for item in polygon]
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(item) for item in coordinates):
            return False
    return True


def summarize_split(dataset: dict) -> tuple[dict, dict]:
    images = dataset.get("images", [])
    annotations = dataset.get("annotations", [])
    categories_list = dataset.get("categories", [])
    if not all(isinstance(value, list) for value in (images, annotations, categories_list)):
        raise ValueError("images, annotations and categories must be lists")

    category_ids = [int(item["id"]) for item in categories_list]
    categories = {int(item["id"]): str(item["name"]) for item in categories_list}
    image_ids_list = [int(item["id"]) for item in images]
    annotation_ids = [int(item["id"]) for item in annotations]
    image_ids = set(image_ids_list)
    image_by_id = {int(item["id"]): item for item in images}
    filenames_list = [str(item.get("file_name", "")) for item in images]

    unknown_image_references = 0
    unknown_category_references = 0
    invalid_bbox = 0
    invalid_bbox_ids: list[int] = []
    out_of_bounds_bbox = 0
    out_of_bounds_bbox_ids: list[int] = []
    invalid_segmentation = 0
    invalid_segmentation_ids: list[int] = []
    category_counts: Counter[str] = Counter()
    category_frames: dict[str, set[int]] = {name: set() for name in categories.values()}
    annotated_image_ids: set[int] = set()
    for annotation in annotations:
        image_id = int(annotation["image_id"])
        category_id = int(annotation["category_id"])
        if image_id not in image_ids:
            unknown_image_references += 1
        else:
            annotated_image_ids.add(image_id)
        if category_id not in categories:
            unknown_category_references += 1
        else:
            name = categories[category_id]
            category_counts[name] += 1
            category_frames[name].add(image_id)

        raw_bbox = annotation.get("bbox")
        try:
            bbox = [float(value) for value in raw_bbox]
        except (TypeError, ValueError):
            bbox = []
        if (
            len(bbox) != 4
            or not all(math.isfinite(value) for value in bbox)
            or bbox[2] <= 0.0
            or bbox[3] <= 0.0
        ):
            invalid_bbox += 1
            invalid_bbox_ids.append(int(annotation["id"]))
        elif image_id in image_by_id:
            image = image_by_id[image_id]
            width = float(image.get("width", 0))
            height = float(image.get("height", 0))
            x, y, box_width, box_height = bbox
            if (
                width <= 0.0
                or height <= 0.0
                or x < -1e-6
                or y < -1e-6
                or x + box_width > width + 1e-6
                or y + box_height > height + 1e-6
            ):
                out_of_bounds_bbox += 1
                out_of_bounds_bbox_ids.append(int(annotation["id"]))
        if not _valid_segmentation(annotation.get("segmentation")):
            invalid_segmentation += 1
            invalid_segmentation_ids.append(int(annotation["id"]))

    gps_rows: list[tuple[float, float]] = []
    missing_or_invalid_gps = 0
    for image in images:
        gps = image.get("gps")
        try:
            latitude, longitude = float(gps[0]), float(gps[1])
        except (TypeError, ValueError, IndexError):
            missing_or_invalid_gps += 1
            continue
        if (
            not math.isfinite(latitude)
            or not math.isfinite(longitude)
            or abs(latitude) > 90.0
            or abs(longitude) > 180.0
        ):
            missing_or_invalid_gps += 1
            continue
        gps_rows.append((latitude, longitude))

    source_names = set(categories.values())
    static_instances = sum(category_counts[name] for name in STATIC_OBSTACLE_CLASSES)
    dynamic_instances = sum(category_counts[name] for name in DYNAMIC_OBSTACLE_CLASSES)
    ignored_instances = sum(category_counts[name] for name in IGNORED_CLASSES)
    integrity = {
        "duplicate_image_ids": len(image_ids_list) - len(set(image_ids_list)),
        "duplicate_annotation_ids": len(annotation_ids) - len(set(annotation_ids)),
        "duplicate_category_ids": len(category_ids) - len(set(category_ids)),
        "duplicate_filenames": len(filenames_list) - len(set(filenames_list)),
        "empty_filenames": sum(not value for value in filenames_list),
        "unknown_image_references": unknown_image_references,
        "unknown_category_references": unknown_category_references,
        "invalid_bbox_count": invalid_bbox,
        "invalid_bbox_examples": invalid_bbox_ids[:20],
        "out_of_bounds_bbox_count": out_of_bounds_bbox,
        "out_of_bounds_bbox_examples": out_of_bounds_bbox_ids[:20],
        "invalid_segmentation_count": invalid_segmentation,
        "invalid_segmentation_examples": invalid_segmentation_ids[:20],
        "missing_or_invalid_gps_count": missing_or_invalid_gps,
    }
    zero_required = (
        "duplicate_image_ids",
        "duplicate_annotation_ids",
        "duplicate_category_ids",
        "duplicate_filenames",
        "empty_filenames",
        "unknown_image_references",
        "unknown_category_references",
        "invalid_bbox_count",
        "out_of_bounds_bbox_count",
        "invalid_segmentation_count",
    )
    integrity["valid_for_instance_segmentation"] = all(
        integrity[key] == 0 for key in zero_required
    )
    summary = {
        "images": len(images),
        "annotations": len(annotations),
        "empty_images": len(image_ids - annotated_image_ids),
        "categories": [
            {"id": category_id, "name": categories[category_id]}
            for category_id in sorted(categories)
        ],
        "category_instances": dict(sorted(category_counts.items())),
        "category_frames": {
            name: len(category_frames[name]) for name in sorted(category_frames)
        },
        "mapped_role_instances": {
            "static_obstacle": static_instances,
            "dynamic_obstacle": dynamic_instances,
            "ignored": ignored_instances,
        },
        "cities": dict(sorted(Counter(str(item.get("city_name", "")) for item in images).items())),
        "videos": len({value for value in map(_video_id, images) if value}),
        "sequences": len({value for value in map(_sequence_id, images) if value}),
        "integrity": integrity,
        "geotagged_images": len(gps_rows),
        "geotagged_fraction": len(gps_rows) / len(images) if images else 0.0,
    }
    metadata = {
        "filenames": set(filenames_list),
        "videos": {value for value in map(_video_id, images) if value},
        "sequences": {value for value in map(_sequence_id, images) if value},
        "gps": np.asarray(gps_rows, dtype=np.float64).reshape(-1, 2),
        "category_id_name": categories,
        "source_names": source_names,
    }
    return summary, metadata


def gps_separation(left: np.ndarray, right: np.ndarray, threshold_m: float) -> dict:
    if len(left) == 0 or len(right) == 0:
        return {
            "minimum_distance_m": None,
            "pairs_below_threshold": None,
            "threshold_m": threshold_m,
        }
    radius_m = 6_371_008.8
    right_rad = np.radians(right)
    minimum = math.inf
    below = 0
    for start in range(0, len(left), 256):
        left_rad = np.radians(left[start : start + 256])
        delta_lat = left_rad[:, None, 0] - right_rad[None, :, 0]
        delta_lon = left_rad[:, None, 1] - right_rad[None, :, 1]
        value = (
            np.sin(delta_lat / 2.0) ** 2
            + np.cos(left_rad[:, None, 0])
            * np.cos(right_rad[None, :, 0])
            * np.sin(delta_lon / 2.0) ** 2
        )
        distance = 2.0 * radius_m * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))
        minimum = min(minimum, float(distance.min()))
        below += int(np.count_nonzero(distance < threshold_m))
    return {
        "minimum_distance_m": minimum,
        "pairs_below_threshold": below,
        "threshold_m": threshold_m,
    }


def audit_archive(path: Path, *, gps_threshold_m: float = 100.0) -> dict:
    path = path.resolve()
    with zipfile.ZipFile(path) as archive:
        members = sorted(
            {
                item.filename: item.file_size
                for item in archive.infolist()
                if not item.is_dir()
            }.items()
        )
        train = _load_json_member(archive, GPS_TRAIN_MEMBER)
        validation = _load_json_member(archive, GPS_VAL_MEMBER)

    train_summary, train_meta = summarize_split(train)
    val_summary, val_meta = summarize_split(validation)
    category_contract = (
        train_meta["category_id_name"] == val_meta["category_id_name"]
        and train_meta["source_names"] == EXPECTED_CLASSES
    )
    separation = gps_separation(train_meta["gps"], val_meta["gps"], gps_threshold_m)
    gps_claim_met = (
        separation["pairs_below_threshold"] == 0
        and separation["minimum_distance_m"] is not None
    )
    gps_claim_fully_verifiable = (
        train_summary["integrity"]["missing_or_invalid_gps_count"] == 0
        and val_summary["integrity"]["missing_or_invalid_gps_count"] == 0
    )
    annotation_integrity = (
        train_summary["integrity"]["valid_for_instance_segmentation"]
        and val_summary["integrity"]["valid_for_instance_segmentation"]
    )
    return {
        "schema": "roadwork-annotation-audit/1",
        "source": {
            "archive": str(path),
            "archive_size_bytes": path.stat().st_size,
            "archive_sha256": sha256_file(path),
            "official_repository_commit": "f32fd3ce00acf379862d6e6abd10a015c534644b",
            "members": [{"name": name, "size_bytes": size} for name, size in members],
        },
        "role_mapping": {
            "static_obstacle": sorted(STATIC_OBSTACLE_CLASSES),
            "dynamic_obstacle": sorted(DYNAMIC_OBSTACLE_CLASSES),
            "ignored": sorted(IGNORED_CLASSES),
            "ignored_rationale": {
                "Bike Lane": "surface marking/context, not an obstacle",
                "Other Roadwork Objects": "catch-all class is too ambiguous for automatic occupancy",
            },
        },
        "splits": {"train": train_summary, "validation": val_summary},
        "cross_split": {
            "filename_overlap": len(train_meta["filenames"] & val_meta["filenames"]),
            "video_overlap": len(train_meta["videos"] & val_meta["videos"]),
            "sequence_overlap": len(train_meta["sequences"] & val_meta["sequences"]),
            "gps_separation": separation,
        },
        "checks": {
            "annotation_integrity": annotation_integrity,
            "category_contract": category_contract,
            "gps_separation_claim_met": gps_claim_met,
            "gps_separation_claim_fully_verifiable": gps_claim_fully_verifiable,
            "image_files_downloaded_and_decoded": False,
            "visual_sample_audit_complete": False,
        },
        "annotations_qualified": bool(annotation_integrity and category_contract and gps_claim_met),
        "training_source_qualified": False,
        "training_blockers": [
            "The 10.6 GB image archive has not been downloaded and decode-audited.",
            "No deterministic visual sample has yet been reviewed against the static/dynamic mapping.",
            "The GPS split can share source videos/sequences; target-domain validation must remain independent.",
            "The 100 m split claim cannot be independently checked for training images without GPS metadata.",
            "ROADWork is a US road-construction camera domain, not the target sweeper camera domain.",
        ],
        "usage_note": (
            "Use only as a candidate cross-domain obstacle pretraining source. Never use ROADWork road, "
            "bike-lane or sidewalk semantics to authorize vehicle motion, and never claim target-vehicle "
            "accuracy without a frozen target-camera test set."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit official ROADWork COCO annotations")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gps-threshold-m", type=float, default=100.0)
    parser.add_argument("--require-training-qualified", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.gps_threshold_m) or args.gps_threshold_m <= 0.0:
        raise SystemExit("--gps-threshold-m must be finite and positive")
    report = audit_archive(args.archive, gps_threshold_m=args.gps_threshold_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_training_qualified and not report["training_source_qualified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
