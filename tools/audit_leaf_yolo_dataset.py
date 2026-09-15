from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.ontology import validate_alignment


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": ("train",),
    "validation": ("valid", "val", "validation"),
    "test": ("test",),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_directory(root: Path, aliases: tuple[str, ...]) -> tuple[str, Path]:
    matches = [(name, root / name) for name in aliases if (root / name / "images").is_dir()]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one split directory from {list(aliases)}, found {[name for name, _ in matches]}"
        )
    return matches[0]


def _signed_area(points: list[tuple[float, float]]) -> float:
    return 0.5 * sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )


def parse_yolo_polygons(path: Path) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 7 or len(parts) % 2 == 0:
            raise ValueError(f"{path}:{line_number}: expected class id plus at least 3 xy pairs")
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: non-numeric YOLO segmentation row") from error
        if class_id != 0:
            raise ValueError(f"{path}:{line_number}: only class id 0 is allowed, got {class_id}")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"{path}:{line_number}: polygon coordinates must be finite and normalized")
        points = list(zip(coordinates[0::2], coordinates[1::2]))
        if len(set(points)) < 3 or abs(_signed_area(points)) < 1e-8:
            raise ValueError(f"{path}:{line_number}: polygon is degenerate")
        if any(points[index] == points[(index + 1) % len(points)] for index in range(len(points))):
            raise ValueError(f"{path}:{line_number}: polygon has duplicate consecutive vertices")
        polygons.append(points)
    return polygons


def _yaml_mentions_class(path: Path, expected_class: str) -> bool:
    text = path.read_text(encoding="utf-8")
    tokens = re.findall(r"[A-Za-z0-9_-]+", text.lower())
    return expected_class.lower() in tokens


def _render_review_sheet(
    records: list[dict[str, Any]],
    output: Path,
    *,
    maximum: int,
    tile_size: tuple[int, int] = (320, 220),
) -> None:
    if not records or maximum <= 0:
        return
    count = min(maximum, len(records))
    indices = sorted({round(index * (len(records) - 1) / max(1, count - 1)) for index in range(count)})
    chosen = [records[index] for index in indices]
    columns = min(3, len(chosen))
    rows = math.ceil(len(chosen) / columns)
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "white")
    for index, record in enumerate(chosen):
        with Image.open(record["image_path"]) as handle:
            source = handle.convert("RGB")
        original_width, original_height = source.size
        source.thumbnail((tile_size[0], tile_size[1] - 24), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", tile_size, (255, 255, 255, 255))
        x_offset = (tile_size[0] - source.width) // 2
        y_offset = 20 + (tile_size[1] - 20 - source.height) // 2
        canvas.alpha_composite(source.convert("RGBA"), (x_offset, y_offset))
        overlay = Image.new("RGBA", tile_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for polygon in record["polygons"]:
            points = [
                (
                    x_offset + x * source.width,
                    y_offset + y * source.height,
                )
                for x, y in polygon
            ]
            draw.polygon(points, fill=(255, 120, 0, 70), outline=(255, 40, 0, 230), width=2)
        canvas = Image.alpha_composite(canvas, overlay)
        caption = f"{record['split']} {Path(record['image_path']).name} {len(record['polygons'])} mask(s)"
        ImageDraw.Draw(canvas).text((4, 3), caption[:52], fill=(0, 0, 0, 255))
        sheet.paste(canvas.convert("RGB"), ((index % columns) * tile_size[0], (index // columns) * tile_size[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)


def audit_dataset(
    root: Path,
    *,
    target_ontology: Path,
    alignment: Path,
    expected_class: str,
    review_images_per_split: int,
    output: Path,
) -> dict[str, Any]:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite leaf dataset audit: {output}")
    yaml_candidates = [path for path in (root / "data.yaml", root / "dataset.yaml") if path.is_file()]
    if len(yaml_candidates) != 1:
        raise ValueError("dataset root must contain exactly one of data.yaml or dataset.yaml")
    yaml_path = yaml_candidates[0]
    if not _yaml_mentions_class(yaml_path, expected_class):
        raise ValueError(f"dataset YAML does not mention expected class {expected_class!r}")

    semantic_report = validate_alignment(
        target_ontology,
        alignment,
        required_use="leaf_coverage_segmentation",
    )
    records: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, int]] = {}
    review_records: dict[str, list[dict[str, Any]]] = {}
    image_hash_splits: dict[str, set[str]] = {}
    for canonical_split, aliases in SPLIT_ALIASES.items():
        directory_name, split_root = _split_directory(root, aliases)
        image_root = split_root / "images"
        label_root = split_root / "labels"
        if not label_root.is_dir():
            raise ValueError(f"missing labels directory: {label_root}")
        images = sorted(path for path in image_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"split {canonical_split} contains no images")
        instance_count = 0
        empty_count = 0
        split_records: list[dict[str, Any]] = []
        for image_path in images:
            relative = image_path.relative_to(image_root)
            label_path = label_root / relative.with_suffix(".txt")
            if not label_path.is_file():
                raise ValueError(f"missing label for {image_path}: {label_path}")
            with Image.open(image_path) as handle:
                handle.verify()
            with Image.open(image_path) as handle:
                width, height = handle.size
            polygons = parse_yolo_polygons(label_path)
            digest = sha256_file(image_path)
            image_hash_splits.setdefault(digest, set()).add(canonical_split)
            instance_count += len(polygons)
            empty_count += int(not polygons)
            record = {
                "split": canonical_split,
                "source_split_directory": directory_name,
                "image": image_path.relative_to(root).as_posix(),
                "image_path": str(image_path),
                "image_sha256": digest,
                "image_bytes": image_path.stat().st_size,
                "width": width,
                "height": height,
                "label": label_path.relative_to(root).as_posix(),
                "label_sha256": sha256_file(label_path),
                "instances": len(polygons),
                "polygons": polygons,
            }
            records.append(record)
            split_records.append(record)
        summaries[canonical_split] = {
            "images": len(images),
            "instances": instance_count,
            "empty_images": empty_count,
        }
        review_records[canonical_split] = split_records

    cross_split_hashes = sorted(
        {digest: sorted(splits) for digest, splits in image_hash_splits.items() if len(splits) > 1}.items()
    )
    if cross_split_hashes:
        raise ValueError(f"identical image content crosses splits: {cross_split_hashes}")
    manifest_records = [
        {key: value for key, value in record.items() if key not in {"image_path", "polygons"}}
        for record in records
    ]
    manifest_digest = hashlib.sha256(
        json.dumps(manifest_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    report = {
        "schema": "fallen-leaf-yolo-audit/1",
        "training_eligible": bool(semantic_report["qualified"]),
        "semantic_alignment": semantic_report,
        "dataset_root": str(root),
        "dataset_yaml": yaml_path.relative_to(root).as_posix(),
        "dataset_yaml_sha256": sha256_file(yaml_path),
        "expected_class": expected_class,
        "splits": summaries,
        "totals": {
            "images": sum(row["images"] for row in summaries.values()),
            "instances": sum(row["instances"] for row in summaries.values()),
            "empty_images": sum(row["empty_images"] for row in summaries.values()),
        },
        "cross_split_image_hashes": [],
        "manifest_sha256": manifest_digest,
        "records": manifest_records,
        "review_policy": (
            "Review every generated sheet and enough full-resolution images to confirm detached leaves on "
            "sweepable ground, living-vegetation exclusions, hard negatives and mask boundary quality. "
            "A pending/rejected semantic alignment never becomes training eligible from structural checks alone."
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    for split, split_records in review_records.items():
        _render_review_sheet(
            split_records,
            output / "review" / f"{split}.jpg",
            maximum=review_images_per_split,
        )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit a three-way YOLO instance-segmentation dataset before fallen-leaf training"
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--target-ontology", required=True, type=Path)
    parser.add_argument("--alignment", required=True, type=Path)
    parser.add_argument("--expected-class", default="fallen-leaves")
    parser.add_argument("--review-images-per-split", type=int, default=12)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-qualified", action="store_true")
    args = parser.parse_args()
    if args.review_images_per_split < 0:
        raise SystemExit("review-images-per-split must be non-negative")
    report = audit_dataset(
        args.root,
        target_ontology=args.target_ontology,
        alignment=args.alignment,
        expected_class=args.expected_class,
        review_images_per_split=args.review_images_per_split,
        output=args.output,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2, ensure_ascii=False))
    if args.require_qualified and not report["training_eligible"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
