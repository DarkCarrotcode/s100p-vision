from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
from typing import Any
import zipfile

import numpy as np
from PIL import Image, ImageDraw


LEAF_CLASS_ID = 16
EXPECTED_SIZE = (1216, 320)
CLASS_NAMES = (
    "asphalt",
    "concrete",
    "metal",
    "road_marking",
    "fabric_leather",
    "glass",
    "plaster",
    "plastic",
    "rubber",
    "sand",
    "gravel",
    "ceramic",
    "cobblestone",
    "brick",
    "grass",
    "wood",
    "leaf",
    "water",
    "human_body",
    "sky",
)
PALETTE = np.asarray(
    [
        [44, 160, 44],
        [31, 119, 180],
        [255, 127, 14],
        [214, 39, 40],
        [140, 86, 75],
        [127, 127, 127],
        [188, 189, 34],
        [255, 152, 150],
        [23, 190, 207],
        [174, 199, 232],
        [196, 156, 148],
        [197, 176, 213],
        [247, 182, 210],
        [199, 199, 199],
        [219, 219, 141],
        [158, 218, 229],
        [57, 59, 121],
        [107, 110, 207],
        [156, 158, 222],
        [99, 121, 57],
    ],
    dtype=np.uint8,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repository: Path) -> str | None:
    try:
        result = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repository.as_posix()}",
                "-C",
                str(repository),
                "rev-parse",
                "HEAD",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _load_label(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        raw = np.asarray(handle)
    if raw.ndim == 2:
        labels = raw.astype(np.int16, copy=False)
    elif raw.ndim == 3 and raw.shape[2] in (3, 4):
        rgb = raw[:, :, :3].astype(np.uint8, copy=False)
        labels = np.full(rgb.shape[:2], -1, dtype=np.int16)
        for class_id, colour in enumerate(PALETTE):
            labels[np.all(rgb == colour, axis=2)] = class_id
        if np.any(labels < 0):
            unknown = np.unique(rgb[labels < 0].reshape(-1, 3), axis=0)
            raise ValueError(f"{path}: RGB mask contains unknown colours, first={unknown[:5].tolist()}")
    else:
        raise ValueError(f"{path}: unsupported semantic-mask shape {raw.shape}")
    values = set(int(value) for value in np.unique(labels))
    invalid = values.difference(range(len(CLASS_NAMES))).difference({255})
    if invalid:
        raise ValueError(f"{path}: invalid class ids {sorted(invalid)}")
    return labels


def _read_split(path: Path) -> list[str]:
    if not path.is_file():
        raise ValueError(f"missing split list: {path}")
    entries = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    duplicates = [name for name, count in Counter(entries).items() if count > 1]
    if duplicates:
        raise ValueError(f"{path}: duplicate ids, first={duplicates[:5]}")
    return entries


def _scene_name(sample_id: str) -> str:
    if "_" not in sample_id:
        raise ValueError(f"sample id lacks scene/frame separator: {sample_id}")
    scene, frame = sample_id.rsplit("_", 1)
    if not frame.isdigit():
        raise ValueError(f"sample id has non-numeric frame: {sample_id}")
    return scene


def _verify_zip(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        members = archive.infolist()
    if bad_member is not None:
        raise ValueError(f"ZIP CRC failure in {bad_member}")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "member_count": len(members),
        "uncompressed_bytes": sum(member.file_size for member in members),
        "crc_check": "passed",
    }


def _render_review_sheet(
    records: list[dict[str, Any]],
    output: Path,
    *,
    maximum: int,
) -> None:
    chosen = [record for record in records if record["leaf_pixels"] > 0][:maximum]
    if not chosen:
        return
    tile_width, tile_height = 608, 188
    columns = min(2, len(chosen))
    rows = math.ceil(len(chosen) / columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    for index, record in enumerate(chosen):
        with Image.open(record["image_path"]) as handle:
            image = handle.convert("RGB")
        labels = _load_label(Path(record["label_path"]))
        leaf = labels == LEAF_CLASS_ID
        overlay = np.asarray(image).copy()
        colour = np.asarray([255, 80, 0], dtype=np.float32)
        overlay[leaf] = np.rint(0.35 * overlay[leaf] + 0.65 * colour).astype(np.uint8)
        rendered = Image.fromarray(overlay, mode="RGB")
        rendered.thumbnail((tile_width, tile_height - 24), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tile_width, tile_height), "white")
        tile.paste(rendered, ((tile_width - rendered.width) // 2, 22))
        caption = (
            f"{record['sample_id']} leaf={record['leaf_pixels']} "
            f"lower1/2={record['leaf_lower_half_fraction']:.2f}"
        )
        ImageDraw.Draw(tile).text((4, 4), caption[:84], fill="black")
        sheet.paste(tile, ((index % columns) * tile_width, (index // columns) * tile_height))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=94)


def audit_dataset(
    dataset_root: Path,
    *,
    output: Path,
    source_repository: Path | None = None,
    source_archive: Path | None = None,
    expected_archive_bytes: int | None = None,
    expected_repository_commit: str | None = None,
    review_images: int = 12,
) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output}")
    image_root = dataset_root / "train" / "image_2"
    label_root = dataset_root / "train" / "semantic"
    if not image_root.is_dir() or not label_root.is_dir():
        raise ValueError("expected train/image_2 and train/semantic under dataset root")

    image_paths = {path.stem: path for path in sorted(image_root.glob("*.png"))}
    label_paths = {path.stem: path for path in sorted(label_root.glob("*.png"))}
    if not image_paths:
        raise ValueError("dataset contains no PNG images")
    if set(image_paths) != set(label_paths):
        missing_labels = sorted(set(image_paths) - set(label_paths))
        missing_images = sorted(set(label_paths) - set(image_paths))
        raise ValueError(
            f"image/label id mismatch: missing_labels={missing_labels[:5]}, missing_images={missing_images[:5]}"
        )

    split_reports: dict[str, Any] = {}
    all_members: set[str] = set()
    for folder in ("list_folder1", "list_folder2"):
        train_ids = _read_split(dataset_root / folder / "train.txt")
        val_ids = _read_split(dataset_root / folder / "val.txt")
        unknown = (set(train_ids) | set(val_ids)).difference(image_paths)
        if unknown:
            raise ValueError(f"{folder}: split references unknown ids, first={sorted(unknown)[:5]}")
        overlap = set(train_ids).intersection(val_ids)
        if overlap:
            raise ValueError(f"{folder}: train/val sample overlap, first={sorted(overlap)[:5]}")
        train_scenes = {_scene_name(name) for name in train_ids}
        val_scenes = {_scene_name(name) for name in val_ids}
        split_reports[folder] = {
            "train_samples": len(train_ids),
            "validation_samples": len(val_ids),
            "covered_samples": len(set(train_ids) | set(val_ids)),
            "train_scenes": len(train_scenes),
            "validation_scenes": len(val_scenes),
            "scene_overlap_count": len(train_scenes & val_scenes),
            "scene_overlap": sorted(train_scenes & val_scenes),
            "sample_overlap_count": 0,
        }
        all_members.update(train_ids)
        all_members.update(val_ids)

    records: list[dict[str, Any]] = []
    histogram = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    ignored_pixels = 0
    scene_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"images": 0, "leaf_images": 0, "leaf_pixels": 0})
    image_hash_ids: dict[str, list[str]] = defaultdict(list)
    dimensions: Counter[str] = Counter()
    for sample_id in sorted(image_paths):
        image_path = image_paths[sample_id]
        label_path = label_paths[sample_id]
        with Image.open(image_path) as handle:
            image_size = handle.size
            image_mode = handle.mode
            handle.verify()
        labels = _load_label(label_path)
        height, width = labels.shape
        if image_size != (width, height):
            raise ValueError(f"{sample_id}: image size {image_size} != label size {(width, height)}")
        dimensions[f"{width}x{height}"] += 1
        valid = labels != 255
        histogram += np.bincount(labels[valid].reshape(-1), minlength=len(CLASS_NAMES))
        ignored_pixels += int(np.count_nonzero(~valid))
        leaf = labels == LEAF_CLASS_ID
        ys, xs = np.nonzero(leaf)
        leaf_pixels = int(len(xs))
        total_pixels = int(width * height)
        if leaf_pixels:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            centroid_y_fraction = float(ys.mean() / max(1, height - 1))
            lower_half_fraction = float(np.count_nonzero(ys >= height / 2) / leaf_pixels)
            bottom_quarter_fraction = float(np.count_nonzero(ys >= 3 * height / 4) / leaf_pixels)
            lower_half_pixels = int(np.count_nonzero(ys >= height / 2))
            bottom_quarter_pixels = int(np.count_nonzero(ys >= 3 * height / 4))
            bbox_top_fraction = float(ys.min() / max(1, height - 1))
        else:
            bbox = None
            centroid_y_fraction = None
            lower_half_fraction = 0.0
            bottom_quarter_fraction = 0.0
            lower_half_pixels = 0
            bottom_quarter_pixels = 0
            bbox_top_fraction = None
        scene = _scene_name(sample_id)
        scene_stats[scene]["images"] += 1
        scene_stats[scene]["leaf_images"] += int(leaf_pixels > 0)
        scene_stats[scene]["leaf_pixels"] += leaf_pixels
        image_sha256 = sha256_file(image_path)
        label_sha256 = sha256_file(label_path)
        image_hash_ids[image_sha256].append(sample_id)
        records.append(
            {
                "sample_id": sample_id,
                "scene": scene,
                "width": width,
                "height": height,
                "image_mode": image_mode,
                "leaf_pixels": leaf_pixels,
                "leaf_fraction": leaf_pixels / total_pixels,
                "leaf_bbox_xyxy": bbox,
                "leaf_centroid_y_fraction": centroid_y_fraction,
                "leaf_lower_half_fraction": lower_half_fraction,
                "leaf_bottom_quarter_fraction": bottom_quarter_fraction,
                "leaf_lower_half_pixels": lower_half_pixels,
                "leaf_bottom_quarter_pixels": bottom_quarter_pixels,
                "leaf_bbox_top_fraction": bbox_top_fraction,
                "image_sha256": image_sha256,
                "label_sha256": label_sha256,
                "image_path": str(image_path),
                "label_path": str(label_path),
            }
        )

    duplicate_groups = [ids for ids in image_hash_ids.values() if len(ids) > 1]
    records.sort(key=lambda item: (-item["leaf_pixels"], item["sample_id"]))
    canonical_manifest = "\n".join(
        f"{item['sample_id']} {item['image_sha256']} {item['label_sha256']}" for item in sorted(records, key=lambda item: item["sample_id"])
    )
    provenance: dict[str, Any] = {}
    if source_repository is not None:
        repository = source_repository.resolve()
        commit = _git_commit(repository)
        if expected_repository_commit and commit != expected_repository_commit:
            raise ValueError(f"repository commit {commit} != expected {expected_repository_commit}")
        provenance["repository"] = {
            "path": str(repository),
            "commit": commit,
            "license_sha256": sha256_file(repository / "LICENSE"),
            "readme_sha256": sha256_file(repository / "README.md"),
        }
    if source_archive is not None:
        archive = source_archive.resolve()
        if expected_archive_bytes is not None and archive.stat().st_size != expected_archive_bytes:
            raise ValueError(
                f"archive has {archive.stat().st_size} bytes; expected {expected_archive_bytes}"
            )
        provenance["archive"] = _verify_zip(archive)

    leaf_records = [item for item in records if item["leaf_pixels"] > 0]
    ground_candidates = sorted(
        leaf_records,
        key=lambda item: (
            -float(item["leaf_bbox_top_fraction"] or 0.0),
            -item["leaf_bottom_quarter_fraction"],
            -item["leaf_pixels"],
            item["sample_id"],
        ),
    )
    scene_candidates = []
    for scene in sorted(scene_stats):
        scene_records = [item for item in leaf_records if item["scene"] == scene]
        if not scene_records:
            continue
        scene_candidates.append(
            max(
                scene_records,
                key=lambda item: (
                    item["leaf_bottom_quarter_pixels"],
                    item["leaf_centroid_y_fraction"],
                    item["leaf_pixels"],
                ),
            )
        )
    report = {
        "schema": "kitti-materials-leaf-audit/1",
        "dataset_root": str(dataset_root),
        "provenance": provenance,
        "ontology": {
            "class_id": LEAF_CLASS_ID,
            "class_name": CLASS_NAMES[LEAF_CLASS_ID],
            "palette_rgb": PALETTE[LEAF_CLASS_ID].tolist(),
            "source_semantics": "material class named leaf",
            "target_semantics": "detached fallen leaves on sweepable ground",
        },
        "integrity": {
            "images": len(image_paths),
            "labels": len(label_paths),
            "unreferenced_samples": sorted(set(image_paths) - all_members),
            "dimensions": dict(sorted(dimensions.items())),
            "expected_size_count": dimensions[f"{EXPECTED_SIZE[0]}x{EXPECTED_SIZE[1]}"],
            "duplicate_image_groups": duplicate_groups,
            "manifest_sha256": hashlib.sha256(canonical_manifest.encode("utf-8")).hexdigest(),
            "ignored_pixels": ignored_pixels,
            "class_pixel_histogram": {
                name: int(histogram[index]) for index, name in enumerate(CLASS_NAMES)
            },
        },
        "splits": split_reports,
        "leaf": {
            "images_with_leaf": len(leaf_records),
            "images_without_leaf": len(records) - len(leaf_records),
            "pixels": int(histogram[LEAF_CLASS_ID]),
            "fraction_of_valid_pixels": float(histogram[LEAF_CLASS_ID] / max(1, histogram.sum())),
            "top_samples": [
                {
                    key: item[key]
                    for key in (
                        "sample_id",
                        "scene",
                        "leaf_pixels",
                        "leaf_fraction",
                        "leaf_bbox_xyxy",
                        "leaf_centroid_y_fraction",
                        "leaf_lower_half_fraction",
                        "leaf_bottom_quarter_fraction",
                    )
                }
                for item in leaf_records[:review_images]
            ],
            "scene_statistics": dict(sorted(scene_stats.items())),
        },
        "semantic_gate": {
            "visual_review_required": True,
            "fallen_leaf_semantics_confirmed": False,
            "training_eligible": False,
            "reason": (
                "The source label is a material category; an overlay review must confirm that leaf pixels "
                "represent detached, ground-contact, sweepable leaves rather than canopy or attached vegetation."
            ),
        },
        "artifacts": {
            "records_csv": "records.csv",
            "review_sheet": "review/top_leaf_pixels.jpg" if leaf_records and review_images > 0 else None,
            "ground_candidate_sheet": "review/lowest_leaf_regions.jpg" if leaf_records and review_images > 0 else None,
            "scene_representative_sheet": "review/scene_representatives.jpg" if leaf_records and review_images > 0 else None,
        },
    }

    output.mkdir(parents=True)
    fieldnames = [
        "sample_id",
        "scene",
        "width",
        "height",
        "image_mode",
        "leaf_pixels",
        "leaf_fraction",
        "leaf_bbox_xyxy",
        "leaf_centroid_y_fraction",
        "leaf_lower_half_fraction",
        "leaf_bottom_quarter_fraction",
        "leaf_lower_half_pixels",
        "leaf_bottom_quarter_pixels",
        "leaf_bbox_top_fraction",
        "image_sha256",
        "label_sha256",
        "image_path",
        "label_path",
    ]
    with (output / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    _render_review_sheet(records, output / "review" / "top_leaf_pixels.jpg", maximum=review_images)
    _render_review_sheet(
        ground_candidates,
        output / "review" / "lowest_leaf_regions.jpg",
        maximum=review_images,
    )
    _render_review_sheet(
        scene_candidates,
        output / "review" / "scene_representatives.jpg",
        maximum=max(review_images, len(scene_candidates)),
    )
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit KITTI-Materials leaf labels before fallen-leaf training.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-repository", type=Path)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--expected-archive-bytes", type=int)
    parser.add_argument("--expected-repository-commit")
    parser.add_argument("--review-images", type=int, default=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = audit_dataset(
        args.dataset_root,
        output=args.output,
        source_repository=args.source_repository,
        source_archive=args.source_archive,
        expected_archive_bytes=args.expected_archive_bytes,
        expected_repository_commit=args.expected_repository_commit,
        review_images=args.review_images,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
