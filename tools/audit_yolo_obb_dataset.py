#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps
import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_key(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0]


def dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    value = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            value = (value << 1) | int(
                pixels[offset + col] > pixels[offset + col + 1]
            )
    return value


def polygon_area(points: list[tuple[float, float]]) -> float:
    return abs(sum(
        left[0] * right[1] - right[0] * left[1]
        for left, right in zip(points, points[1:] + points[:1])
    )) / 2.0


def orientation(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (
        c[0] - a[0]
    )


def proper_intersection(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    first = orientation(a, b, c)
    second = orientation(a, b, d)
    third = orientation(c, d, a)
    fourth = orientation(c, d, b)
    return first * second < 0.0 and third * fourth < 0.0


def parse_obb_label(
    path: Path,
    class_names: dict[int, str],
) -> tuple[list[tuple[int, list[tuple[float, float]]]], list[str]]:
    records: list[tuple[int, list[tuple[float, float]]]] = []
    errors: list[str] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 9:
            errors.append(f"{path.name}:{line_number}: expected 9 fields")
            continue
        try:
            class_value = float(fields[0])
            coordinates = [float(value) for value in fields[1:]]
        except ValueError:
            errors.append(f"{path.name}:{line_number}: non-numeric field")
            continue
        if not math.isfinite(class_value) or not class_value.is_integer():
            errors.append(f"{path.name}:{line_number}: invalid class id")
            continue
        class_id = int(class_value)
        if class_id not in class_names:
            errors.append(f"{path.name}:{line_number}: unknown class {class_id}")
            continue
        if not all(math.isfinite(value) for value in coordinates):
            errors.append(f"{path.name}:{line_number}: non-finite coordinate")
            continue
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            errors.append(f"{path.name}:{line_number}: coordinate outside [0,1]")
            continue
        points = list(zip(coordinates[0::2], coordinates[1::2]))
        if len(set(points)) != 4:
            errors.append(f"{path.name}:{line_number}: repeated OBB vertex")
            continue
        if proper_intersection(points[0], points[1], points[2], points[3]) or (
            proper_intersection(points[1], points[2], points[3], points[0])
        ):
            errors.append(f"{path.name}:{line_number}: self-intersecting OBB")
            continue
        if polygon_area(points) <= 1e-8:
            errors.append(f"{path.name}:{line_number}: degenerate OBB polygon")
            continue
        records.append((class_id, points))
    return records, errors


def load_dataset_config(path: Path) -> tuple[dict[str, str], dict[int, str]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dataset YAML must contain an object")
    raw_names = payload.get("names")
    if isinstance(raw_names, list):
        names = {index: str(name) for index, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(index): str(name) for index, name in raw_names.items()}
    else:
        raise ValueError("dataset YAML requires names as a list or object")
    if not names or sorted(names) != list(range(len(names))):
        raise ValueError("dataset class ids must be contiguous from zero")
    split_paths = {}
    for key, display in (("train", "train"), ("val", "validation"), ("test", "test")):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"dataset YAML requires a non-empty {key} path")
        split_paths[display] = value
    return split_paths, names


def _inside(root: Path, candidate: Path) -> Path:
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"dataset path escapes root: {candidate}")
    return resolved


def audit_dataset(
    dataset_root: Path,
    *,
    repository_commit: str,
    near_duplicate_hamming_distance: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = dataset_root.resolve()
    yaml_path = root / "data.yaml"
    split_paths, class_names = load_dataset_config(yaml_path)
    if (
        len(repository_commit) != 40
        or any(character not in "0123456789abcdef" for character in repository_commit)
    ):
        raise ValueError("repository_commit must be a lowercase 40-character git hash")
    if near_duplicate_hamming_distance < 0 or near_duplicate_hamming_distance > 8:
        raise ValueError("near_duplicate_hamming_distance must be between 0 and 8")

    split_reports: dict[str, dict[str, Any]] = {}
    class_instances: Counter[int] = Counter()
    class_images: Counter[int] = Counter()
    exact_hashes: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    source_keys: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    perceptual_records: list[tuple[str, str, int]] = []
    invalid_examples: list[str] = []
    decoded_records: list[dict[str, Any]] = []
    dataset_identity = hashlib.sha256()
    total_instances = 0
    total_empty_labels = 0
    total_missing_labels = 0
    total_orphan_labels = 0
    total_decode_errors = 0

    for split, configured in split_paths.items():
        image_directory = _inside(root, root / configured)
        label_directory = _inside(root, image_directory.parent / "labels")
        image_paths = sorted(
            path
            for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_paths = sorted(label_directory.glob("*.txt"))
        label_by_stem = {path.stem: path for path in label_paths}
        image_stems = {path.stem for path in image_paths}
        orphan_labels = sorted(set(label_by_stem) - image_stems)
        total_orphan_labels += len(orphan_labels)
        if orphan_labels:
            invalid_examples.extend(
                f"{split}: orphan label {name}.txt" for name in orphan_labels[:10]
            )

        dimensions: Counter[str] = Counter()
        split_instances: Counter[int] = Counter()
        split_class_images: Counter[int] = Counter()
        split_invalid = 0
        split_empty = 0
        split_missing = 0
        split_decode_errors = 0
        for image_path in image_paths:
            relative_image = image_path.relative_to(root).as_posix()
            label_path = label_by_stem.get(image_path.stem)
            if label_path is None:
                split_missing += 1
                total_missing_labels += 1
                invalid_examples.append(f"{split}: missing label for {image_path.name}")
                continue
            image_digest = sha256(image_path)
            label_digest = sha256(label_path)
            try:
                with Image.open(image_path) as opened:
                    opened.load()
                    width, height = opened.size
                    if width < 2 or height < 2:
                        raise ValueError("image dimensions are smaller than 2x2")
                    perceptual = dhash(opened)
            except Exception as exc:
                split_decode_errors += 1
                total_decode_errors += 1
                invalid_examples.append(
                    f"{split}: cannot decode {image_path.name}: {exc}"
                )
                continue
            dimensions[f"{width}x{height}"] += 1
            labels, errors = parse_obb_label(label_path, class_names)
            split_invalid += len(errors)
            invalid_examples.extend(f"{split}: {error}" for error in errors[:10])
            if not labels:
                split_empty += 1
                total_empty_labels += 1
            present = {class_id for class_id, _ in labels}
            for class_id in present:
                split_class_images[class_id] += 1
                class_images[class_id] += 1
            for class_id, _ in labels:
                split_instances[class_id] += 1
                class_instances[class_id] += 1
                total_instances += 1

            reference = (split, relative_image)
            exact_hashes[image_digest].append(reference)
            source_keys[source_key(image_path)].append(reference)
            perceptual_records.append((split, relative_image, perceptual))
            dataset_identity.update(
                json.dumps(
                    [split, relative_image, image_digest, label_digest],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            decoded_records.append({
                "split": split,
                "image": image_path,
                "labels": labels,
                "classes": sorted(present),
                "sha256": image_digest,
            })

        split_reports[split] = {
            "image_count": len(image_paths),
            "label_count": len(label_paths),
            "decoded_image_count": len(image_paths) - split_decode_errors,
            "missing_label_count": split_missing,
            "orphan_label_count": len(orphan_labels),
            "empty_label_count": split_empty,
            "invalid_annotation_count": split_invalid,
            "decode_error_count": split_decode_errors,
            "instances_by_class": {
                class_names[index]: split_instances[index] for index in class_names
            },
            "images_by_class": {
                class_names[index]: split_class_images[index] for index in class_names
            },
            "dimensions": dict(sorted(dimensions.items())),
        }

    def crossing_groups(
        groups: dict[str, list[tuple[str, str]]],
    ) -> list[dict[str, Any]]:
        result = []
        for identity, references in groups.items():
            if len({split for split, _ in references}) > 1:
                result.append({
                    "identity": identity,
                    "members": [
                        {"split": split, "image": image}
                        for split, image in references
                    ],
                })
        return sorted(result, key=lambda item: item["identity"])

    exact_cross_split = crossing_groups(exact_hashes)
    source_cross_split = crossing_groups(source_keys)
    near_cross_split_count = 0
    near_cross_split_examples = []
    for index, (left_split, left_path, left_hash) in enumerate(perceptual_records):
        for right_split, right_path, right_hash in perceptual_records[index + 1:]:
            if left_split == right_split:
                continue
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= near_duplicate_hamming_distance:
                near_cross_split_count += 1
                if len(near_cross_split_examples) < 50:
                    near_cross_split_examples.append({
                        "hamming_distance": distance,
                        "left": {"split": left_split, "image": left_path},
                        "right": {"split": right_split, "image": right_path},
                    })

    checks = {
        "all_images_decode": total_decode_errors == 0,
        "one_label_file_per_image": total_missing_labels == 0,
        "no_orphan_label_files": total_orphan_labels == 0,
        "all_obb_annotations_valid": sum(
            split["invalid_annotation_count"] for split in split_reports.values()
        ) == 0,
        "no_exact_image_content_crosses_splits": not exact_cross_split,
        "no_publisher_source_key_crosses_splits": not source_cross_split,
    }
    report = {
        "schema": "sanitation-yolo-obb-dataset-audit/1",
        "evidence_scope": "external_public_dataset_structural_audit",
        "dataset_root": str(root),
        "dataset_yaml": {
            "path": str(yaml_path),
            "sha256": sha256(yaml_path),
        },
        "repository_commit": repository_commit,
        "dataset_fingerprint_sha256": dataset_identity.hexdigest(),
        "class_names": {str(index): name for index, name in class_names.items()},
        "splits": split_reports,
        "summary": {
            "image_count": len(decoded_records),
            "instance_count": total_instances,
            "empty_label_count": total_empty_labels,
            "instances_by_class": {
                class_names[index]: class_instances[index] for index in class_names
            },
            "images_by_class": {
                class_names[index]: class_images[index] for index in class_names
            },
        },
        "split_integrity": {
            "exact_cross_split_group_count": len(exact_cross_split),
            "exact_cross_split_examples": exact_cross_split[:50],
            "publisher_source_key_cross_split_group_count": len(source_cross_split),
            "publisher_source_key_cross_split_examples": source_cross_split[:50],
            "dhash_algorithm": "64-bit horizontal difference hash at 9x8 grayscale",
            "near_duplicate_hamming_threshold": near_duplicate_hamming_distance,
            "near_duplicate_cross_split_pair_count": near_cross_split_count,
            "near_duplicate_cross_split_examples": near_cross_split_examples,
            "near_duplicate_requires_visual_review": near_cross_split_count > 0,
        },
        "checks": checks,
        "structural_audit_passed": all(checks.values()),
        "semantic_qualification": {
            "cig_butt_as_litter_candidate": "pending_visual_review",
            "non_cig_butt_as_hard_negative_candidate": "pending_visual_review",
            "fallen_leaf_positive_source": False,
            "target_vehicle_domain": False,
        },
        "qualified_for_sanitation_leaf_training": False,
        "qualified_for_target_vehicle": False,
        "invalid_examples": invalid_examples[:100],
        "limitations": [
            "OBB annotations are quadrilaterals, not instance segmentation masks.",
            "The dataset is smartphone/campus imagery rather than the target sweeper camera domain.",
            "dHash is only a review aid and cannot prove scene independence.",
            "The root MIT file and README publisher claim must be retained with redistributed data.",
            "This dataset contains no qualified fallen-leaf positive class.",
        ],
    }
    return report, decoded_records


def render_contact_sheet(
    records: list[dict[str, Any]],
    class_names: dict[int, str],
    output: Path,
    *,
    per_class: int = 12,
) -> dict[str, Any]:
    chosen: list[tuple[int, dict[str, Any]]] = []
    for class_id in sorted(class_names):
        candidates = [record for record in records if class_id in record["classes"]]
        candidates.sort(key=lambda record: (record["sha256"], str(record["image"])))
        chosen.extend((class_id, record) for record in candidates[:per_class])
    tile_width, tile_height, caption_height = 320, 240, 26
    columns = 4
    rows = max(1, math.ceil(len(chosen) / columns))
    canvas = Image.new(
        "RGB", (columns * tile_width, rows * (tile_height + caption_height)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    colors = {0: (255, 40, 40), 1: (40, 180, 255)}
    for index, (focus_class, record) in enumerate(chosen):
        with Image.open(record["image"]) as opened:
            image = ImageOps.contain(
                opened.convert("RGB"),
                (tile_width, tile_height),
                Image.Resampling.LANCZOS,
            )
        x0 = (index % columns) * tile_width
        y0 = (index // columns) * (tile_height + caption_height)
        paste_x = x0 + (tile_width - image.width) // 2
        paste_y = y0 + (tile_height - image.height) // 2
        canvas.paste(image, (paste_x, paste_y))
        for class_id, points in record["labels"]:
            polygon = [
                (paste_x + x * image.width, paste_y + y * image.height)
                for x, y in points
            ]
            draw.line(polygon + [polygon[0]], fill=colors.get(class_id, "yellow"), width=3)
        caption = (
            f"{class_names[focus_class]} | {record['split']} | "
            f"{record['image'].name[:28]}"
        )
        draw.rectangle(
            (x0, y0 + tile_height, x0 + tile_width, y0 + tile_height + caption_height),
            fill="white",
        )
        draw.text((x0 + 4, y0 + tile_height + 5), caption, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    return {
        "path": str(output),
        "sha256": sha256(output),
        "images": len(chosen),
        "per_class_requested": per_class,
        "legend": {"red": class_names.get(0), "blue": class_names.get(1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a YOLO OBB dataset without treating OBBs as segmentation masks"
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repository-commit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-sheet")
    parser.add_argument("--contact-sheet-per-class", type=int, default=12)
    parser.add_argument("--near-duplicate-hamming-distance", type=int, default=2)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit report: {output}")
    if args.contact_sheet_per_class < 1:
        raise ValueError("contact_sheet_per_class must be positive")
    report, records = audit_dataset(
        Path(args.dataset),
        repository_commit=args.repository_commit,
        near_duplicate_hamming_distance=args.near_duplicate_hamming_distance,
    )
    class_names = {int(index): name for index, name in report["class_names"].items()}
    if args.contact_sheet:
        contact_sheet = Path(args.contact_sheet).resolve()
        if contact_sheet.exists():
            raise FileExistsError(f"refusing to overwrite contact sheet: {contact_sheet}")
        report["contact_sheet"] = render_contact_sheet(
            records,
            class_names,
            contact_sheet,
            per_class=args.contact_sheet_per_class,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "structural_audit_passed": report["structural_audit_passed"],
        "images": report["summary"]["image_count"],
        "instances": report["summary"]["instance_count"],
        "exact_cross_split_groups": report["split_integrity"][
            "exact_cross_split_group_count"
        ],
        "source_key_cross_split_groups": report["split_integrity"][
            "publisher_source_key_cross_split_group_count"
        ],
        "near_duplicate_cross_split_pairs": report["split_integrity"][
            "near_duplicate_cross_split_pair_count"
        ],
    }, ensure_ascii=False))
    raise SystemExit(0 if report["structural_audit_passed"] else 2)


if __name__ == "__main__":
    main()
