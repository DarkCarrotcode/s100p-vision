from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Iterable


CLASS_NAMES = ["litter", "leaf", "static_obstacle", "dynamic_obstacle"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# TACO's published polygons contain five coordinates up to one source pixel
# outside an image (global normalized minimum -0.002110).  Clip only this
# audited raster-rounding range; larger geometry errors remain fatal.
BOUNDARY_TOLERANCE = 0.0025


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_polygons(path: Path, class_map: dict[int, int]) -> tuple[list[str], Counter[int], int]:
    if not path.is_file():
        raise FileNotFoundError(f"missing segmentation label: {path}")
    output: list[str] = []
    counts: Counter[int] = Counter()
    clipped_values = 0
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        values = raw.split()
        if len(values) < 7 or (len(values) - 1) % 2:
            raise ValueError(
                f"segmentation polygon required at {path}:{line_number}; "
                f"received {len(values)} columns"
            )
        source_class = int(values[0])
        if source_class not in class_map:
            raise ValueError(f"unmapped class {source_class} at {path}:{line_number}")
        coordinates = [float(value) for value in values[1:]]
        if not all(-BOUNDARY_TOLERANCE <= value <= 1.0 + BOUNDARY_TOLERANCE for value in coordinates):
            raise ValueError(f"non-normalized polygon at {path}:{line_number}")
        sanitized = [min(1.0, max(0.0, value)) for value in coordinates]
        clipped_values += sum(original != clean for original, clean in zip(coordinates, sanitized))
        target_class = class_map[source_class]
        output.append(" ".join([str(target_class), *(f"{value:.6f}" for value in sanitized)]))
        counts[target_class] += 1
    return output, counts, clipped_values


def _dataset_records(root: Path, split: str, source: str, class_map: dict[int, int]) -> list[dict]:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    if not image_dir.is_dir():
        return []
    records = []
    for image in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        records.append({
            "source": source,
            "image": image.resolve(),
            "labels": [(label_dir / f"{image.stem}.txt", class_map)],
        })
    return records


def _goose_records(leaf_report: Path, obstacle_report: Path, split: str) -> list[dict]:
    merged: dict[str, dict] = {}
    report_split = "validation" if split == "val" else split
    specifications = [
        (leaf_report, {0: 1}, "leaf"),
        (obstacle_report, {0: 2, 1: 3}, "obstacle"),
    ]
    for report_path, class_map, task in specifications:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        for record in payload.get(report_split, {}).get("records", []):
            source_image = str(Path(record["source_image"]).resolve()).casefold()
            item = merged.setdefault(source_image, {
                "source": "goose",
                "image": Path(record["source_image"]).resolve(),
                "labels": [],
                "goose_tasks": [],
            })
            item["labels"].append((Path(record["label"]).resolve(), class_map))
            item["goose_tasks"].append(task)
    incomplete = [str(item["image"]) for item in merged.values() if set(item["goose_tasks"]) != {"leaf", "obstacle"}]
    if incomplete:
        raise ValueError(f"GOOSE images must have both leaf and obstacle labels; first incomplete: {incomplete[0]}")
    return list(merged.values())


def _materialize(records: Iterable[dict], output: Path, split: str) -> tuple[dict[str, list[Path]], Counter[int], list[dict]]:
    by_source: dict[str, list[Path]] = defaultdict(list)
    class_counts: Counter[int] = Counter()
    audit = []
    for record in records:
        image = Path(record["image"])
        if not image.is_file():
            raise FileNotFoundError(f"missing source image: {image}")
        image_hash = _sha256(image)
        filename = f"{record['source']}_{image_hash[:16]}{image.suffix.lower()}"
        target_image = output / "images" / split / filename
        target_label = output / "labels" / split / f"{Path(filename).stem}.txt"
        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)
        if target_image.exists() or target_label.exists():
            raise ValueError(f"duplicate materialized image content in {split}: {image}")
        try:
            os.link(image, target_image)
            storage = "hardlink"
        except OSError:
            shutil.copy2(image, target_image)
            storage = "copy"
        lines: list[str] = []
        local_counts: Counter[int] = Counter()
        clipped_values = 0
        for label, class_map in record["labels"]:
            parsed, counts, clipped = _read_polygons(Path(label), class_map)
            lines.extend(parsed)
            local_counts.update(counts)
            clipped_values += clipped
        target_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        class_counts.update(local_counts)
        by_source[record["source"]].append(target_image.resolve())
        audit.append({
            "source": record["source"], "source_image": str(image),
            "image": str(target_image.resolve()), "sha256": image_hash,
            "storage": storage, "instances": {CLASS_NAMES[key]: value for key, value in sorted(local_counts.items())},
            "boundary_values_clipped": clipped_values,
        })
    return dict(by_source), class_counts, audit


def _balanced_manifest(by_source: dict[str, list[Path]], seed: int) -> list[Path]:
    if not by_source or any(not paths for paths in by_source.values()):
        raise ValueError("every configured training source must contain images")
    target = max(len(paths) for paths in by_source.values())
    rng = random.Random(seed)
    result: list[Path] = []
    for source, paths in sorted(by_source.items()):
        shuffled = paths.copy()
        rng.shuffle(shuffled)
        result.extend(shuffled[index % len(shuffled)] for index in range(target))
    rng.shuffle(result)
    return result


def _write_manifest(path: Path, images: Iterable[Path]) -> int:
    lines = [item.as_posix() for item in images]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _domain_view(output: Path, split: str, source: str, images: list[Path]) -> tuple[Path, int]:
    root = output / "domains" / f"{split}_{source}"
    image_dir, label_dir = root / "images", root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for image in images:
        target_image = image_dir / image.name
        source_label = output / "labels" / split / f"{image.stem}.txt"
        target_label = label_dir / source_label.name
        try:
            os.link(image, target_image)
        except OSError:
            shutil.copy2(image, target_image)
        shutil.copy2(source_label, target_label)
    yaml_path = output / f"dataset_{split}_{source}.yaml"
    yaml = [
        f"path: {root.as_posix()}", "train: images", "val: images",
        *(["test: images"] if split == "test" else []), "names:",
        *[f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)],
    ]
    yaml_path.write_text("\n".join(yaml) + "\n", encoding="utf-8")
    return yaml_path, len(images)


def prepare_shared_dataset(
    taco: Path, goose_leaf_report: Path, goose_obstacle_report: Path, output: Path,
    *, vehicle: Path | None = None, seed: int = 42,
) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for split in all_records:
        all_records[split].extend(_dataset_records(taco.resolve(), split, "taco", {0: 0}))
    for split in ("train", "val"):
        all_records[split].extend(_goose_records(goose_leaf_report.resolve(), goose_obstacle_report.resolve(), split))
    if vehicle is not None:
        for split in all_records:
            all_records[split].extend(_dataset_records(vehicle.resolve(), split, "vehicle", {0: 0, 1: 1, 2: 2, 3: 3}))

    sources_by_split: dict[str, dict[str, list[Path]]] = {}
    counts_by_split: dict[str, Counter[int]] = {}
    audit_by_split: dict[str, list[dict]] = {}
    hashes_by_split: dict[str, set[str]] = {}
    for split, records in all_records.items():
        sources, counts, audit = _materialize(records, output, split)
        sources_by_split[split], counts_by_split[split], audit_by_split[split] = sources, counts, audit
        hashes_by_split[split] = {item["sha256"] for item in audit}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = hashes_by_split[first] & hashes_by_split[second]
        if overlap:
            raise ValueError(f"image SHA-256 leakage between {first} and {second}: {next(iter(overlap))}")

    balanced_train = _balanced_manifest(sources_by_split["train"], seed)
    val = [path for paths in sources_by_split["val"].values() for path in paths]
    test = [path for paths in sources_by_split["test"].values() for path in paths]
    manifests = {
        "train": _write_manifest(output / "train.txt", balanced_train),
        "val": _write_manifest(output / "val.txt", val),
        "test": _write_manifest(output / "test.txt", test),
    }
    domain_manifests: dict[str, int] = {}
    for split in ("val", "test"):
        for source, paths in sorted(sources_by_split[split].items()):
            manifest_name = f"{split}_{source}.txt"
            domain_manifests[manifest_name] = _write_manifest(output / manifest_name, paths)
            _domain_view(output, split, source, paths)
    yaml = [
        f"path: {output.as_posix()}", "train: train.txt", "val: val.txt", "test: test.txt", "names:",
        *[f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES)],
    ]
    (output / "dataset.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    report = {
        "schema": "sanitation-shared-segmentation-dataset/1",
        "classes": CLASS_NAMES, "seed": seed,
        "policy": {
            "train": "Source-balanced by repeated manifest entries; images remain unique on disk.",
            "val": "Unique images from all available validation domains.",
            "test": "Unique frozen source tests; never repeated into train or val.",
            "target_vehicle": "When supplied, finalized four-class human-reviewed polygons are preserved without remapping.",
        },
        "manifest_records": manifests,
        "domain_manifests": domain_manifests,
        "unique_images": {split: len(audit) for split, audit in audit_by_split.items()},
        "unique_images_by_source": {
            split: {source: len(paths) for source, paths in sorted(sources.items())}
            for split, sources in sources_by_split.items()
        },
        "instances": {
            split: {CLASS_NAMES[key]: value for key, value in sorted(counts.items())}
            for split, counts in counts_by_split.items()
        },
        "records": audit_by_split,
    }
    report_path = output / "merge_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an audited four-class YOLO segmentation dataset for one shared nano model")
    parser.add_argument("--taco", required=True, help="Binary TACO segmentation dataset root")
    parser.add_argument("--goose-leaf-report", required=True)
    parser.add_argument("--goose-obstacle-report", required=True)
    parser.add_argument("--vehicle", help="Optional finalized target-vehicle four-class dataset root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = prepare_shared_dataset(
        Path(args.taco), Path(args.goose_leaf_report), Path(args.goose_obstacle_report), Path(args.output),
        vehicle=Path(args.vehicle) if args.vehicle else None, seed=args.seed,
    )
    print(json.dumps({key: report[key] for key in ("manifest_records", "unique_images", "instances")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
