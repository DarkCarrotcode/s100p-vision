from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_rows(path: Path, class_count: int) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: detection row must contain five values")
        try:
            class_id = int(parts[0])
            values = tuple(float(value) for value in parts[1:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: non-numeric detection row") from error
        if not 0 <= class_id < class_count:
            raise ValueError(f"{path}:{line_number}: class id {class_id} is out of range")
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{path}:{line_number}: bbox values must be finite and normalized")
        cx, cy, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_number}: bbox size must be positive")
        if cx - width / 2 < -1e-7 or cy - height / 2 < -1e-7:
            raise ValueError(f"{path}:{line_number}: bbox starts outside image")
        if cx + width / 2 > 1.0 + 1e-7 or cy + height / 2 > 1.0 + 1e-7:
            raise ValueError(f"{path}:{line_number}: bbox ends outside image")
        rows.append((class_id, cx, cy, width, height))
    return rows


def render_review(records: list[dict[str, Any]], output: Path, maximum: int = 24) -> None:
    if not records or maximum <= 0:
        return
    count = min(maximum, len(records))
    indices = sorted({round(i * (len(records) - 1) / max(1, count - 1)) for i in range(count)})
    chosen = [records[index] for index in indices]
    tiles = []
    for record in chosen:
        image = Image.open(record["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for class_id, cx, cy, width, height in record["rows"]:
            x1 = (cx - width / 2) * image.width
            y1 = (cy - height / 2) * image.height
            x2 = (cx + width / 2) * image.width
            y2 = (cy + height / 2) * image.height
            draw.rectangle((x1, y1, x2, y2), outline=(255, 50, 20), width=max(2, image.width // 640))
            draw.text((x1, max(0, y1 - 13)), record["names"][class_id], fill=(255, 50, 20))
        image.thumbnail((400, 225), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (400, 250), "white")
        tile.paste(image, ((400 - image.width) // 2, 25))
        ImageDraw.Draw(tile).text((4, 4), Path(record["image_path"]).name[:52], fill="black")
        tiles.append(tile)
    columns = min(3, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new("RGB", (columns * 400, rows * 250), (230, 230, 230))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 400, (index // columns) * 250))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=94)


def audit(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite dataset audit: {output}")
    yaml_path = root / "dataset.yaml"
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = payload.get("names")
    if isinstance(raw_names, dict):
        names = [str(raw_names[key]) for key in sorted(raw_names, key=int)]
    elif isinstance(raw_names, list):
        names = [str(value) for value in raw_names]
    else:
        raise ValueError("dataset YAML names must be a list or indexed mapping")
    image_hash_splits: dict[str, set[str]] = {}
    all_records = []
    split_reports = {}
    for split in SPLITS:
        image_root = root / "images" / split
        label_root = root / "labels" / split
        images = sorted(path for path in image_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        label_paths = sorted(label_root.glob("*.txt"))
        expected_labels = {path.stem for path in images}
        actual_labels = {path.stem for path in label_paths}
        if expected_labels != actual_labels:
            raise ValueError(
                f"{split} image/label stems differ: missing={sorted(expected_labels-actual_labels)}, "
                f"extra={sorted(actual_labels-expected_labels)}"
            )
        counts: Counter[str] = Counter()
        records = []
        for image_path in images:
            with Image.open(image_path) as handle:
                handle.verify()
            with Image.open(image_path) as handle:
                size = handle.size
            rows = parse_rows(label_root / f"{image_path.stem}.txt", len(names))
            digest = sha256(image_path)
            image_hash_splits.setdefault(digest, set()).add(split)
            counts.update(names[row[0]] for row in rows)
            record = {
                "split": split,
                "image_path": str(image_path),
                "image_sha256": digest,
                "label_sha256": sha256(label_root / f"{image_path.stem}.txt"),
                "width": size[0],
                "height": size[1],
                "rows": rows,
                "names": names,
            }
            records.append(record)
            all_records.append(record)
        split_reports[split] = {
            "images": len(images),
            "annotations": sum(counts.values()),
            "empty_images": sum(not record["rows"] for record in records),
            "class_counts": dict(sorted(counts.items())),
        }
        render_review(records, output / "review" / f"{split}.jpg")
    cross_split = {
        digest: sorted(splits) for digest, splits in image_hash_splits.items() if len(splits) > 1
    }
    if cross_split:
        raise ValueError(f"image content crosses splits: {cross_split}")
    manifest = [
        {key: value for key, value in record.items() if key not in {"image_path", "rows", "names"}}
        for record in all_records
    ]
    report = {
        "schema": "yolo-detection-dataset-audit/1",
        "dataset_root": str(root),
        "dataset_yaml": str(yaml_path),
        "dataset_yaml_sha256": sha256(yaml_path),
        "class_names": names,
        "splits": split_reports,
        "cross_split_image_hashes": 0,
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "all_images_decode": True,
        "all_labels_paired": True,
        "all_boxes_finite_normalized_in_bounds": True,
        "records": manifest,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a three-way YOLO detection dataset")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
