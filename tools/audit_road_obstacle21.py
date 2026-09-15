from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw


EXPECTED_ARCHIVE_BYTES = 207_582_233
EXPECTED_ARCHIVE_MD5 = "895fb36d18765482cc291f69e63d6da6"
SEMANTIC_SUFFIX = "_labels_semantic.png"
COLOR_SUFFIX = "_labels_semantic_color.png"
COLOR_BY_ID = {
    0: (255, 255, 255),
    1: (255, 102, 0),
    255: (0, 0, 0),
}


def hash_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(path: Path) -> dict[str, Any]:
    if path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError(f"archive has {path.stat().st_size} bytes; expected {EXPECTED_ARCHIVE_BYTES}")
    md5 = hash_file(path, "md5")
    if md5 != EXPECTED_ARCHIVE_MD5:
        raise ValueError(f"archive MD5 {md5} != official {EXPECTED_ARCHIVE_MD5}")
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        members = archive.infolist()
    if bad_member is not None:
        raise ValueError(f"ZIP CRC failure in {bad_member}")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "md5": md5,
        "sha256": hash_file(path),
        "members": len(members),
        "uncompressed_bytes": sum(member.file_size for member in members),
        "crc_check": "passed",
    }


def _source_key(name: str) -> str:
    if name.startswith("validation_"):
        return "validation"
    return name.split("_", 1)[0]


def _overlay_tile(image_path: Path, label_path: Path, caption: str, size: tuple[int, int]) -> Image.Image:
    with Image.open(image_path) as handle:
        image = np.asarray(handle.convert("RGB"))
    labels = np.asarray(Image.open(label_path))
    rendered = image.copy()
    obstacle = labels == 1
    void = labels == 255
    rendered[obstacle] = np.rint(0.35 * rendered[obstacle] + 0.65 * np.asarray([255, 80, 0])).astype(np.uint8)
    rendered[void] = np.rint(0.75 * rendered[void]).astype(np.uint8)
    tile_width, tile_height = size
    picture = Image.fromarray(rendered)
    picture.thumbnail((tile_width, tile_height - 24), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", size, "white")
    tile.paste(picture, ((tile_width - picture.width) // 2, 22))
    ImageDraw.Draw(tile).text((4, 4), caption[:94], fill="black")
    return tile


def _render_sheet(records: list[dict[str, Any]], output: Path) -> None:
    if not records:
        return
    tile_size = (480, 294)
    columns = 2
    rows = math.ceil(len(records) / columns)
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "white")
    for index, record in enumerate(records):
        caption = (
            f"{record['id']} obstacle={record['obstacle_pixels']} "
            f"components={record['obstacle_components']}"
        )
        tile = _overlay_tile(Path(record["image_path"]), Path(record["label_path"]), caption, tile_size)
        sheet.paste(tile, ((index % columns) * tile_size[0], (index // columns) * tile_size[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def audit_dataset(root: Path, archive: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    archive = archive.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output}")
    image_root = root / "images"
    label_root = root / "labels_masks"
    sources_path = root / "image-sources.txt"
    if not image_root.is_dir() or not label_root.is_dir() or not sources_path.is_file():
        raise ValueError("expected images, labels_masks and image-sources.txt")

    archive_report = _verify_archive(archive)
    images = {path.stem: path for path in sorted(image_root.glob("*.webp"))}
    label_paths = sorted(
        path for path in label_root.glob(f"*{SEMANTIC_SUFFIX}")
        if not path.name.endswith(COLOR_SUFFIX)
    )
    labels = {path.name[: -len(SEMANTIC_SUFFIX)]: path for path in label_paths}
    colors = {
        path.name[: -len(COLOR_SUFFIX)]: path
        for path in sorted(label_root.glob(f"*{COLOR_SUFFIX}"))
    }
    if not images or not labels:
        raise ValueError("no images or semantic labels found")
    if set(labels) != set(colors):
        raise ValueError("semantic and color-label ids differ")
    missing_images = sorted(set(labels) - set(images))
    if missing_images:
        raise ValueError(f"labels lack matching images: {missing_images[:5]}")

    records: list[dict[str, Any]] = []
    pixel_counts: Counter[int] = Counter()
    image_hash_ids: dict[str, list[str]] = defaultdict(list)
    dimensions: Counter[str] = Counter()
    for sample_id, image_path in sorted(images.items()):
        with Image.open(image_path) as handle:
            image_size = handle.size
            image_mode = handle.mode
            handle.verify()
        image_hash_ids[hash_file(image_path)].append(sample_id)
        dimensions[f"{image_size[0]}x{image_size[1]}"] += 1
        if sample_id not in labels:
            continue
        with Image.open(labels[sample_id]) as handle:
            label = np.asarray(handle)
        with Image.open(colors[sample_id]) as handle:
            color = np.asarray(handle.convert("RGB"))
        if label.ndim != 2 or label.shape != (image_size[1], image_size[0]):
            raise ValueError(f"{sample_id}: image/label dimensions differ")
        values = set(int(value) for value in np.unique(label))
        if not values.issubset(COLOR_BY_ID):
            raise ValueError(f"{sample_id}: invalid semantic ids {sorted(values)}")
        for value in values:
            observed = np.unique(color[label == value].reshape(-1, 3), axis=0)
            if observed.shape != (1, 3) or tuple(int(v) for v in observed[0]) != COLOR_BY_ID[value]:
                raise ValueError(f"{sample_id}: color mask disagrees for label {value}")
        counts = Counter(int(value) for value in label.reshape(-1))
        pixel_counts.update(counts)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats((label == 1).astype(np.uint8), 8)
        component_areas = sorted((int(value) for value in stats[1:, cv2.CC_STAT_AREA]), reverse=True)
        records.append(
            {
                "id": sample_id,
                "source": _source_key(sample_id),
                "width": image_size[0],
                "height": image_size[1],
                "image_mode": image_mode,
                "free_pixels": counts[0],
                "obstacle_pixels": counts[1],
                "void_pixels": counts[255],
                "obstacle_fraction_in_roi": counts[1] / max(1, counts[0] + counts[1]),
                "obstacle_components": component_count - 1,
                "component_areas": component_areas,
                "image_sha256": hash_file(image_path),
                "label_sha256": hash_file(labels[sample_id]),
                "color_label_sha256": hash_file(colors[sample_id]),
                "image_path": str(image_path),
                "label_path": str(labels[sample_id]),
                "color_label_path": str(colors[sample_id]),
            }
        )

    duplicate_groups = [ids for ids in image_hash_ids.values() if len(ids) > 1]
    unlabeled_ids = sorted(set(images) - set(labels))
    validation_hashes = {record["image_sha256"] for record in records}
    unlabeled_hashes = {hash_file(images[sample_id]) for sample_id in unlabeled_ids}
    manifest = "\n".join(
        f"{record['id']} {record['image_sha256']} {record['label_sha256']} {record['color_label_sha256']}"
        for record in records
    )
    source_lines = [line.strip() for line in sources_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    source_map = {}
    for line in source_lines:
        if ":" not in line:
            raise ValueError(f"invalid image source line: {line}")
        key, value = line.split(":", 1)
        source_map[key.strip()] = value.strip()

    report = {
        "schema": "road-obstacle21-audit/1",
        "dataset_root": str(root),
        "provenance": {
            "zenodo_record": "https://zenodo.org/records/5281633",
            "doi": "10.5281/zenodo.5281633",
            "license": "CC BY 4.0",
            "version": "2.0.0",
            "archive": archive_report,
            "image_sources": source_map,
            "image_sources_sha256": hash_file(sources_path),
        },
        "integrity": {
            "images": len(images),
            "validation_labels": len(labels),
            "validation_color_labels": len(colors),
            "unlabeled_test_images": len(unlabeled_ids),
            "dimensions": dict(sorted(dimensions.items())),
            "duplicate_image_groups": duplicate_groups,
            "validation_unlabeled_sha256_overlap": len(validation_hashes & unlabeled_hashes),
            "manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
        },
        "validation": {
            "images": len(records),
            "free_pixels": pixel_counts[0],
            "obstacle_pixels": pixel_counts[1],
            "void_pixels": pixel_counts[255],
            "obstacle_components": sum(record["obstacle_components"] for record in records),
            "all_images_have_obstacles": all(record["obstacle_pixels"] > 0 for record in records),
        },
        "records": records,
        "usage": {
            "candidate_cross_domain_evaluation_eligible": True,
            "candidate_training_eligible": False,
            "threshold_selection_eligible": False,
            "target_vehicle_deployment_eligible": False,
            "motion_authorized": False,
            "reason": (
                "Only 30 public validation masks are labeled; benchmark test labels are private. "
                "This opened validation set is reserved for one-way cross-domain diagnostics, not training or deployment claims."
            ),
        },
        "artifacts": {"review_sheet": "review/validation_overlay.jpg"},
    }
    output.mkdir(parents=True)
    _render_sheet(records, output / "review" / "validation_overlay.jpg")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the official RoadObstacle21 validation package.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_dataset(args.root, args.archive, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
