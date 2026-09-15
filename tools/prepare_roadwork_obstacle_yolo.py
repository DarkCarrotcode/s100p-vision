from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import zipfile

from PIL import Image

from tools.audit_roadwork_annotations import (
    DYNAMIC_OBSTACLE_CLASSES,
    IGNORED_CLASSES,
    STATIC_OBSTACLE_CLASSES,
    sha256_file,
)


CLASS_NAMES = ("static_obstacle", "dynamic_obstacle")
SPLIT_POLICIES = {
    "pittsburgh_domain": {
        "train": "annotations/instances_train_pittsburgh_only.json",
        "val": "annotations/instances_val_pittsburgh_only.json",
    },
    "gps": {
        "train": "annotations/instances_train_gps_split.json",
        "val": "annotations/instances_val_gps_split.json",
    },
}
KNOWN_INVALID_ANNOTATIONS = {
    17793: "ROADWork validation Fence has zero-width bbox and zero area",
    37439: (
        "The same zero-width Fence appears under a different annotation id in "
        "instances_val_pittsburgh_only.json"
    ),
}


def _read_member(archive: zipfile.ZipFile, name: str) -> dict:
    try:
        with archive.open(name) as stream:
            value = json.load(stream)
    except KeyError as error:
        raise ValueError(f"annotation archive is missing {name!r}") from error
    if not isinstance(value, dict):
        raise ValueError(f"annotation member root must be an object: {name}")
    return value


def _role_id(name: str) -> int | None:
    if name in STATIC_OBSTACLE_CLASSES:
        return 0
    if name in DYNAMIC_OBSTACLE_CLASSES:
        return 1
    if name in IGNORED_CLASSES:
        return None
    raise ValueError(f"unreviewed ROADWork source class: {name}")


def _polygon_area(coordinates: list[float]) -> float:
    points = list(zip(coordinates[0::2], coordinates[1::2]))
    return abs(sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )) / 2.0


def _annotation_invalid_reason(annotation: dict) -> str | None:
    raw_bbox = annotation.get("bbox")
    try:
        bbox = [float(value) for value in raw_bbox]
    except (TypeError, ValueError):
        return "bbox is not four numeric values"
    if (
        len(bbox) != 4
        or not all(math.isfinite(value) for value in bbox)
        or bbox[2] <= 0.0
        or bbox[3] <= 0.0
    ):
        return "bbox is non-finite or has non-positive extent"
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        return "polygon segmentation is absent"
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            return "polygon has fewer than three points or an odd coordinate count"
        try:
            coordinates = [float(value) for value in polygon]
        except (TypeError, ValueError):
            return "polygon has a non-numeric coordinate"
        if not all(math.isfinite(value) for value in coordinates):
            return "polygon has a non-finite coordinate"
        if _polygon_area(coordinates) <= 0.0:
            return "polygon has zero area"
    return None


def _normalize_polygon(
    polygon: list,
    width: int,
    height: int,
    *,
    boundary_tolerance_px: float,
) -> tuple[list[float], int]:
    coordinates = [float(value) for value in polygon]
    clipped = 0
    normalized = []
    for index in range(0, len(coordinates), 2):
        x, y = coordinates[index], coordinates[index + 1]
        if (
            x < -boundary_tolerance_px
            or y < -boundary_tolerance_px
            or x > width + boundary_tolerance_px
            or y > height + boundary_tolerance_px
        ):
            raise ValueError(
                f"polygon coordinate exceeds image by more than {boundary_tolerance_px}px: "
                f"({x}, {y}) outside {width}x{height}"
            )
        clean_x = min(float(width), max(0.0, x))
        clean_y = min(float(height), max(0.0, y))
        clipped += int(clean_x != x) + int(clean_y != y)
        normalized.extend((clean_x / width, clean_y / height))
    return normalized, clipped


def _group_id(image: dict) -> str:
    video_info = image.get("video_info")
    if isinstance(video_info, dict) and str(video_info.get("vid_id", "")).strip():
        return f"video:{str(video_info['vid_id']).strip()}"
    filename = str(image.get("file_name", ""))
    pittsburgh_sequence = re.match(r"^(pgh[^_]+)_", filename, flags=re.IGNORECASE)
    if pittsburgh_sequence:
        return f"pgh-sequence:{pittsburgh_sequence.group(1).casefold()}"
    if filename.upper().startswith("IMG_"):
        # Conservatively keep camera-roll images as one atomic source group.
        return "ungrouped-camera-roll:IMG"
    return f"ungrouped:{filename}"


def _load_selection(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    filenames = {
        line.strip().replace("\\", "/").split("/")[-1]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not filenames:
        raise ValueError("selection manifest contains no filenames")
    return filenames


def _materialize_split(
    dataset: dict,
    images_root: Path,
    output: Path,
    split: str,
    *,
    selected_filenames: set[str] | None,
    boundary_tolerance_px: float,
) -> tuple[dict, set[str], set[str], set[str]]:
    categories = {int(item["id"]): str(item["name"]) for item in dataset.get("categories", [])}
    expected = STATIC_OBSTACLE_CLASSES | DYNAMIC_OBSTACLE_CLASSES | IGNORED_CLASSES
    if set(categories.values()) != expected:
        raise ValueError("ROADWork category vocabulary differs from the reviewed 17-class contract")
    image_by_id = {int(item["id"]): item for item in dataset.get("images", [])}
    annotations_by_image: dict[int, list[dict]] = {image_id: [] for image_id in image_by_id}
    for annotation in dataset.get("annotations", []):
        image_id = int(annotation["image_id"])
        if image_id not in annotations_by_image:
            raise ValueError(f"annotation references unknown image id: {image_id}")
        annotations_by_image[image_id].append(annotation)

    image_output = output / "images" / split
    label_output = output / "labels" / split
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    records = []
    image_hashes: set[str] = set()
    groups: set[str] = set()
    source_instances: Counter[str] = Counter()
    role_polygons: Counter[str] = Counter()
    ignored_instances: Counter[str] = Counter()
    filtered_annotations = []
    multipart_annotations = 0
    duplicate_polygon_parts = 0
    duplicate_polygon_records = []
    boundary_values_clipped = 0
    empty_images = 0

    selected_found: set[str] = set()
    for image_id, image in sorted(image_by_id.items()):
        filename = str(image.get("file_name", ""))
        if selected_filenames is not None and filename not in selected_filenames:
            continue
        selected_found.add(filename)
        source_image = images_root / filename
        if not source_image.is_file():
            raise FileNotFoundError(f"missing ROADWork source image: {source_image}")
        with Image.open(source_image) as decoded:
            decoded.load()
            width, height = decoded.size
        declared = (int(image.get("width", 0)), int(image.get("height", 0)))
        if declared != (width, height):
            raise ValueError(
                f"decoded/declaration size mismatch for {filename}: {(width, height)} != {declared}"
            )
        image_hash = sha256_file(source_image)
        if image_hash in image_hashes:
            raise ValueError(f"duplicate image content within {split}: {filename}")
        image_hashes.add(image_hash)
        group = _group_id(image)
        groups.add(group)
        stem = f"roadwork_{image_hash[:20]}"
        destination_image = image_output / f"{stem}{source_image.suffix.lower()}"
        destination_label = label_output / f"{stem}.txt"
        try:
            os.link(source_image, destination_image)
            storage = "hardlink"
        except OSError:
            shutil.copy2(source_image, destination_image)
            storage = "copy"

        lines = []
        record_roles: Counter[str] = Counter()
        record_filtered = []
        seen_output_parts: dict[tuple[int, tuple[float, ...]], int] = {}
        for annotation in annotations_by_image[image_id]:
            annotation_id = int(annotation["id"])
            category_id = int(annotation["category_id"])
            if category_id not in categories:
                raise ValueError(f"annotation references unknown category id: {category_id}")
            source_name = categories[category_id]
            source_instances[source_name] += 1
            role_id = _role_id(source_name)
            if role_id is None:
                ignored_instances[source_name] += 1
                continue
            invalid_reason = _annotation_invalid_reason(annotation)
            if invalid_reason is not None:
                if annotation_id not in KNOWN_INVALID_ANNOTATIONS:
                    raise ValueError(
                        f"unexpected invalid annotation {annotation_id}: {invalid_reason}"
                    )
                filtered = {
                    "annotation_id": annotation_id,
                    "image_id": image_id,
                    "filename": filename,
                    "source_class": source_name,
                    "observed_reason": invalid_reason,
                    "reviewed_reason": KNOWN_INVALID_ANNOTATIONS[annotation_id],
                }
                filtered_annotations.append(filtered)
                record_filtered.append(annotation_id)
                continue
            segments = annotation["segmentation"]
            multipart_annotations += int(len(segments) > 1)
            for polygon in segments:
                normalized, clipped = _normalize_polygon(
                    polygon,
                    width,
                    height,
                    boundary_tolerance_px=boundary_tolerance_px,
                )
                boundary_values_clipped += clipped
                token = tuple(round(value, 10) for value in normalized)
                output_token = (role_id, token)
                if output_token in seen_output_parts:
                    duplicate_polygon_parts += 1
                    duplicate_polygon_records.append({
                        "filename": filename,
                        "role": CLASS_NAMES[role_id],
                        "kept_annotation_id": seen_output_parts[output_token],
                        "removed_annotation_id": annotation_id,
                    })
                    continue
                seen_output_parts[output_token] = annotation_id
                lines.append(
                    f"{role_id} " + " ".join(f"{value:.8f}" for value in normalized)
                )
                role_name = CLASS_NAMES[role_id]
                role_polygons[role_name] += 1
                record_roles[role_name] += 1
        destination_label.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        empty_images += int(not lines)
        records.append({
            "source_image": str(source_image.resolve()),
            "source_filename": filename,
            "source_image_id": image_id,
            "source_image_sha256": image_hash,
            "source_group": group,
            "image": str(destination_image.resolve()),
            "label": str(destination_label.resolve()),
            "label_sha256": sha256_file(destination_label),
            "storage": storage,
            "decoded_size": [width, height],
            "role_polygons": dict(sorted(record_roles.items())),
            "filtered_annotation_ids": record_filtered,
        })

    return ({
        "images": len(records),
        "empty_images_after_mapping": empty_images,
        "source_instances": dict(sorted(source_instances.items())),
        "role_polygons": dict(sorted(role_polygons.items())),
        "ignored_instances": dict(sorted(ignored_instances.items())),
        "filtered_annotations": filtered_annotations,
        "multipart_annotations": multipart_annotations,
        "duplicate_polygon_parts_removed": duplicate_polygon_parts,
        "duplicate_polygon_records": duplicate_polygon_records,
        "boundary_values_clipped": boundary_values_clipped,
        "records": records,
    }, image_hashes, groups, selected_found)


def prepare_dataset(
    annotations: Path,
    images: Path,
    output: Path,
    *,
    split_policy: str = "pittsburgh_domain",
    selection_manifest: Path | None = None,
    boundary_tolerance_px: float = 0.5,
    allow_source_group_overlap: bool = False,
) -> dict:
    annotations = annotations.resolve()
    images = images.resolve()
    output = output.resolve()
    selection_manifest = selection_manifest.resolve() if selection_manifest else None
    if split_policy not in SPLIT_POLICIES:
        raise ValueError(f"unknown split policy: {split_policy}")
    if not math.isfinite(boundary_tolerance_px) or boundary_tolerance_px < 0.0:
        raise ValueError("boundary_tolerance_px must be finite and non-negative")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    selection = _load_selection(selection_manifest)
    selection_report_path = None
    selection_report_sha256 = None
    extraction_report_path = None
    extraction_report_sha256 = None
    if selection_manifest is not None:
        candidate_selection_report = selection_manifest.parent / "selection_report.json"
        if candidate_selection_report.is_file():
            selection_report = json.loads(
                candidate_selection_report.read_text(encoding="utf-8")
            )
            if selection_report.get("schema") not in {
                "roadwork-obstacle-subset-selection/1",
                "roadwork-obstacle-subset-selection/2",
                "roadwork-obstacle-subset-selection/3",
            }:
                raise ValueError("selection report has an unsupported schema")
            if selection_report.get("total_selected_images") != len(selection):
                raise ValueError("selection report count does not match the selection manifest")
            selection_report_path = candidate_selection_report.resolve()
            selection_report_sha256 = sha256_file(candidate_selection_report)
        candidate_extraction_report = images.parent / "extraction_report.json"
        if candidate_extraction_report.is_file():
            extraction_report = json.loads(
                candidate_extraction_report.read_text(encoding="utf-8")
            )
            extracted_filenames = {
                str(record.get("member", "")).replace("\\", "/").rsplit("/", 1)[-1]
                for record in extraction_report.get("records", [])
            }
            if extraction_report.get("complete") is not True:
                raise ValueError("selective image extraction report is incomplete")
            if extraction_report.get("completed_members") != len(selection):
                raise ValueError("extraction report count does not match the selection manifest")
            if extracted_filenames != selection:
                raise ValueError("extraction report members do not match the selection manifest")
            extraction_report_path = candidate_extraction_report.resolve()
            extraction_report_sha256 = sha256_file(candidate_extraction_report)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    hashes_by_split = {}
    groups_by_split = {}
    selected_found_all: set[str] = set()
    with zipfile.ZipFile(annotations) as archive:
        for split, member in SPLIT_POLICIES[split_policy].items():
            dataset = _read_member(archive, member)
            split_filenames = {
                str(item.get("file_name", "")) for item in dataset.get("images", [])
            }
            split_selection = selection & split_filenames if selection is not None else None
            result, hashes, groups, selected_found = _materialize_split(
                dataset,
                images,
                output,
                split,
                selected_filenames=split_selection,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            results[split] = result
            hashes_by_split[split] = hashes
            groups_by_split[split] = groups
            selected_found_all.update(selected_found)
    if selection is not None:
        missing_selection = sorted(selection - selected_found_all)
        if missing_selection:
            raise ValueError(
                "selection manifest contains filenames absent from both source splits; "
                f"first: {missing_selection[0]}"
            )
    image_overlap = hashes_by_split["train"] & hashes_by_split["val"]
    group_overlap = groups_by_split["train"] & groups_by_split["val"]
    if image_overlap:
        raise ValueError(f"image SHA-256 leakage across train/val: {next(iter(image_overlap))}")
    if group_overlap and not allow_source_group_overlap:
        raise ValueError(
            f"source group leakage across train/val: {next(iter(sorted(group_overlap)))}; "
            "choose pittsburgh_domain or explicitly allow source-only diagnostic overlap"
        )

    yaml = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: static_obstacle\n"
        "  1: dynamic_obstacle\n"
    )
    (output / "dataset.yaml").write_text(yaml, encoding="utf-8")
    source_members = SPLIT_POLICIES[split_policy]
    report = {
        "schema": "roadwork-obstacle-yolo-dataset/1",
        "source": {
            "annotation_archive": str(annotations),
            "annotation_archive_sha256": sha256_file(annotations),
            "image_root": str(images),
            "members": source_members,
            "license": "Open Data Commons Attribution License v1.0",
            "official_repository_commit": "f32fd3ce00acf379862d6e6abd10a015c534644b",
        },
        "split_policy": split_policy,
        "classes": list(CLASS_NAMES),
        "role_mapping": {
            "static_obstacle": sorted(STATIC_OBSTACLE_CLASSES),
            "dynamic_obstacle": sorted(DYNAMIC_OBSTACLE_CLASSES),
            "ignored": sorted(IGNORED_CLASSES),
        },
        "splits": results,
        "cross_split": {
            "image_sha256_overlap": len(image_overlap),
            "source_group_overlap": len(group_overlap),
            "source_group_overlap_examples": sorted(group_overlap)[:20],
            "overlap_explicitly_allowed": allow_source_group_overlap,
        },
        "selection_manifest": str(selection_manifest) if selection_manifest else None,
        "selection_manifest_sha256": (
            sha256_file(selection_manifest) if selection_manifest else None
        ),
        "selection_report": str(selection_report_path) if selection_report_path else None,
        "selection_report_sha256": selection_report_sha256,
        "extraction_report": str(extraction_report_path) if extraction_report_path else None,
        "extraction_report_sha256": extraction_report_sha256,
        "boundary_tolerance_px": boundary_tolerance_px,
        "candidate_training_eligible": bool(
            results["train"]["images"] > 0
            and results["val"]["images"] > 0
            and not image_overlap
            and (not group_overlap or allow_source_group_overlap)
        ),
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
        "warning": (
            "This is a cross-domain candidate pretraining dataset. ROADWork imagery and source "
            "validation cannot establish target-sweeper accuracy, free space or motion safety."
        ),
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert audited ROADWork polygons to two-role YOLO segmentation")
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-policy", choices=sorted(SPLIT_POLICIES), default="pittsburgh_domain")
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--boundary-tolerance-px", type=float, default=0.5)
    parser.add_argument("--allow-source-group-overlap", action="store_true")
    args = parser.parse_args()
    report = prepare_dataset(
        args.annotations,
        args.images,
        args.output,
        split_policy=args.split_policy,
        selection_manifest=args.selection_manifest,
        boundary_tolerance_px=args.boundary_tolerance_px,
        allow_source_group_overlap=args.allow_source_group_overlap,
    )
    print(json.dumps({
        "split_policy": report["split_policy"],
        "candidate_training_eligible": report["candidate_training_eligible"],
        "target_vehicle_deployment_eligible": report["target_vehicle_deployment_eligible"],
        "cross_split": report["cross_split"],
        "splits": {
            split: {key: value for key, value in payload.items() if key != "records"}
            for split, payload in report["splits"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
