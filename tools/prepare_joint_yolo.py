from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_source(value: str) -> tuple[str, Path]:
    """Parse NAME=ROOT while keeping Windows drive letters intact."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be NAME=DATASET_ROOT")
    name, raw_root = value.split("=", 1)
    name = name.strip()
    root = Path(raw_root.strip()).resolve()
    if not name or not raw_root.strip():
        raise argparse.ArgumentTypeError("source must be NAME=DATASET_ROOT")
    return name, root


def image_to_label(image: Path, root: Path, split: str) -> Path:
    relative = image.relative_to(root / "images" / split)
    return root / "labels" / split / relative.with_suffix(".txt")


def validate_detection_label(label: Path) -> int:
    if not label.is_file():
        raise FileNotFoundError(f"missing label for joint dataset: {label}")
    instance_count = 0
    for line_number, raw_line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(
                f"joint detector requires five-column YOLO boxes; got {len(values)} "
                f"columns at {label}:{line_number}"
            )
        class_id = int(float(values[0]))
        coords = [float(value) for value in values[1:]]
        if class_id != 0:
            raise ValueError(f"expected binary class 0 at {label}:{line_number}")
        if any(value < 0.0 or value > 1.0 for value in coords):
            raise ValueError(f"coordinate outside [0, 1] at {label}:{line_number}")
        instance_count += 1
    return instance_count


def image_integrity_error(image: Path) -> str | None:
    """Fully decode an image so truncated files are excluded before resampling."""
    try:
        with Image.open(image) as opened:
            image_format = (opened.format or "").lower()
            width, height = opened.size
            opened.load()
        if image_format not in {suffix.lstrip(".") for suffix in IMAGE_SUFFIXES}:
            return f"unsupported decoded format {image_format!r}"
        if width < 10 or height < 10:
            return f"image is too small: {width}x{height}"
    except Exception as error:  # Pillow raises several decoder-specific classes.
        return f"{type(error).__name__}: {error}"
    return None


def collect_split(root: Path, split: str) -> tuple[list[Path], int, list[dict[str, str]]]:
    image_root = root / "images" / split
    if not image_root.is_dir():
        raise FileNotFoundError(f"missing image split: {image_root}")
    images = sorted(
        path.resolve()
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"no images found below {image_root}")
    with ThreadPoolExecutor(max_workers=min(8, len(images))) as executor:
        errors = list(executor.map(image_integrity_error, images))
    excluded = [
        {"image": image.as_posix(), "reason": error}
        for image, error in zip(images, errors)
        if error is not None
    ]
    valid_images = [image for image, error in zip(images, errors) if error is None]
    if not valid_images:
        raise ValueError(f"no decodable images found below {image_root}")
    instances = sum(
        validate_detection_label(image_to_label(image, root, split)) for image in valid_images
    )
    return valid_images, instances, excluded


def resample_exact(items: list[Path], target: int, rng: random.Random) -> list[Path]:
    """Deterministically sample or cycle a source to exactly target records."""
    if not items:
        raise ValueError("cannot resample an empty source")
    if target <= 0:
        raise ValueError("target must be positive")
    result: list[Path] = []
    while len(result) < target:
        cycle = list(items)
        rng.shuffle(cycle)
        result.extend(cycle[: target - len(result)])
    return result


def write_manifest(path: Path, images: Iterable[Path]) -> str:
    content = "".join(f"{image.as_posix()}\n" for image in images)
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def prepare_joint_dataset(
    sources: list[tuple[str, Path]], output: Path, seed: int = 42, target_per_source: int | None = None
) -> dict:
    if len(sources) < 2:
        raise ValueError("at least two sources are required for a joint dataset")
    names = [name for name, _ in sources]
    if len(set(names)) != len(names):
        raise ValueError("source names must be unique")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    collected: dict[str, dict[str, list[Path]]] = {}
    report_sources: dict[str, dict] = {}
    for name, raw_root in sources:
        root = raw_root.resolve()
        split_images: dict[str, list[Path]] = {}
        split_report: dict[str, dict] = {}
        for split in SPLITS:
            images, instances, excluded = collect_split(root, split)
            split_images[split] = images
            split_report[split] = {
                "unique_images": len(images),
                "instances": instances,
                "corrupt_images_excluded": excluded,
            }
        # The same physical path may not be used in more than one split.
        split_sets = {split: set(images) for split, images in split_images.items()}
        overlap = {
            f"{left}/{right}": len(split_sets[left] & split_sets[right])
            for index, left in enumerate(SPLITS)
            for right in SPLITS[index + 1 :]
        }
        if any(overlap.values()):
            raise ValueError(f"split overlap in source {name}: {overlap}")
        collected[name] = split_images
        report_sources[name] = {
            "root": root.as_posix(),
            "splits": split_report,
            "physical_path_overlap": overlap,
        }

    largest = max(len(collected[name]["train"]) for name in names)
    target = largest if target_per_source is None else target_per_source
    if target <= 0:
        raise ValueError("target_per_source must be positive")
    rng = random.Random(seed)
    balanced_train: list[Path] = []
    for name in names:
        selected = resample_exact(collected[name]["train"], target, rng)
        balanced_train.extend(selected)
        report_sources[name]["train_records_after_resampling"] = len(selected)
        report_sources[name]["train_mean_repeats"] = len(selected) / len(collected[name]["train"])
    rng.shuffle(balanced_train)

    # Validation and test remain unique. Per-domain test YAMLs are still the
    # authoritative metrics; combined manifests are only integration aids.
    unique_val = [image for name in names for image in collected[name]["val"]]
    unique_test = [image for name in names for image in collected[name]["test"]]
    manifest_hashes = {
        "train.txt": write_manifest(output / "train.txt", balanced_train),
        "val.txt": write_manifest(output / "val.txt", unique_val),
        "test.txt": write_manifest(output / "test.txt", unique_test),
    }
    dataset_yaml = (
        f"path: {output.as_posix()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "test: test.txt\n"
        "names:\n"
        "  0: litter\n"
    )
    (output / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    report = {
        "seed": seed,
        "strategy": "equal records per source by deterministic cycling; val/test stay unique",
        "target_train_records_per_source": target,
        "joint_train_records": len(balanced_train),
        "joint_val_unique_images": len(unique_val),
        "joint_test_unique_images": len(unique_test),
        "sources": report_sources,
        "manifest_sha256": manifest_hashes,
        "metric_policy": (
            "Do not use the combined test score as the acceptance result. "
            "Evaluate every original domain test separately."
        ),
    }
    (output / "joint_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an audited, source-balanced YOLO detection manifest")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=parse_source,
        help="Repeat NAME=DATASET_ROOT at least twice",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-per-source",
        type=int,
        help="Training records per source; default is the largest source size",
    )
    args = parser.parse_args()
    report = prepare_joint_dataset(args.source, args.output, args.seed, args.target_per_source)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
