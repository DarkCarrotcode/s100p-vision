from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np


EXPECTED_ARCHIVE_BYTES = 37_756_896
EXPECTED_ARCHIVE_SHA256 = "53b6d3ab000f08b1fb59d70c1398eecc4d82a7baf4e9cf74fbf60d1858abe9ac"
EXPECTED_SPLIT_COUNTS = {"train": 1036, "test": 1203}
EXPECTED_SHAPE = (1024, 2048)
MASK_SUFFIXES = (
    "labelIds.png",
    "labelTrainIds.png",
    "instanceIds.png",
    "color.png",
    "polygons.json",
)
FRAME_PATTERN = re.compile(
    r"^(?P<location>.+)_(?P<sequence>\d{6})_(?P<frame>\d{6})_gtCoarse_labelIds\.png$"
)


def sha256_file(path: Path, block_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_bytes):
            digest.update(block)
    return digest.hexdigest()


def sequence_key(filename: str) -> str:
    match = FRAME_PATTERN.match(filename)
    if match is None:
        raise ValueError(f"unexpected LostAndFound filename: {filename}")
    return f"{match.group('location')}::{match.group('sequence')}"


def discover_records(labels_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in sorted(labels_root.rglob("*_gtCoarse_labelIds.png")):
        relative = path.relative_to(labels_root)
        if len(relative.parts) != 3 or relative.parts[0] not in EXPECTED_SPLIT_COUNTS:
            raise ValueError(f"unexpected label path: {relative.as_posix()}")
        stem = path.name[: -len("labelIds.png")]
        assets = {
            suffix: path.with_name(f"{stem}{suffix}") for suffix in MASK_SUFFIXES
        }
        missing = [suffix for suffix, candidate in assets.items() if not candidate.is_file()]
        if missing:
            raise FileNotFoundError(f"missing assets for {relative.as_posix()}: {missing}")
        records.append(
            {
                "split": relative.parts[0],
                "location": relative.parts[1],
                "sequence": sequence_key(path.name),
                "label_ids": assets["labelIds.png"],
                "train_ids": assets["labelTrainIds.png"],
                "instance_ids": assets["instanceIds.png"],
                "color": assets["color.png"],
                "polygons": assets["polygons.json"],
            }
        )
    if not records:
        raise ValueError(f"no LostAndFound labels found below {labels_root}")
    return records


def mask_histogram(path: Path, *, allowed_values: set[int] | None = None) -> Counter[int]:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"cannot decode mask: {path}")
    if mask.ndim != 2:
        raise ValueError(f"mask is not single-channel: {path} has shape {mask.shape}")
    if mask.shape != EXPECTED_SHAPE:
        raise ValueError(f"unexpected mask shape: {path} has {mask.shape}")
    values, counts = np.unique(mask, return_counts=True)
    histogram = Counter(dict(zip(map(int, values), map(int, counts))))
    if allowed_values is not None and not set(histogram).issubset(allowed_values):
        raise ValueError(f"unexpected values in {path}: {sorted(set(histogram) - allowed_values)}")
    return histogram


def integer_quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        str(percent): ordered[int((len(ordered) - 1) * percent / 100.0)]
        for percent in (0, 10, 25, 50, 75, 90, 95, 99, 100)
    }


def _archive_audit(path: Path) -> dict[str, object]:
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError(f"annotation archive size mismatch: {size} != {EXPECTED_ARCHIVE_BYTES}")
    if digest != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(f"annotation archive SHA-256 mismatch: {digest}")
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        members = len(archive.infolist())
    if bad_member is not None:
        raise ValueError(f"annotation archive CRC failure: {bad_member}")
    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": digest,
        "zip_members": members,
        "crc_complete": True,
    }


def audit(labels_root: Path, archive_path: Path) -> dict[str, object]:
    records = discover_records(labels_root)
    split_counts = Counter(str(record["split"]) for record in records)
    if dict(split_counts) != EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"split counts differ from current official archive: {dict(split_counts)}"
        )

    sequence_splits: dict[str, set[str]] = {}
    label_histogram: Counter[int] = Counter()
    train_histogram: Counter[int] = Counter()
    positive_frames = Counter()
    source_object_frames = Counter()
    non_hazard_object_only_frames = Counter()
    hazard_sequences: dict[str, set[str]] = {split: set() for split in EXPECTED_SPLIT_COUNTS}
    source_object_sequences: dict[str, set[str]] = {
        split: set() for split in EXPECTED_SPLIT_COUNTS
    }
    component_widths: list[int] = []
    component_heights: list[int] = []
    component_areas: list[int] = []
    hazard_x_min = EXPECTED_SHAPE[1]
    hazard_y_min = EXPECTED_SHAPE[0]
    hazard_x_max = -1
    hazard_y_max = -1
    per_split_sequences: dict[str, set[str]] = {split: set() for split in EXPECTED_SPLIT_COUNTS}
    for index, record in enumerate(records, start=1):
        split = str(record["split"])
        sequence = str(record["sequence"])
        per_split_sequences[split].add(sequence)
        sequence_splits.setdefault(sequence, set()).add(split)
        label_counts = mask_histogram(Path(record["label_ids"]))
        label_histogram.update(label_counts)
        has_source_object = any(label_id >= 2 for label_id in label_counts)
        if has_source_object:
            source_object_frames[split] += 1
            source_object_sequences[split].add(sequence)
        train_counts = mask_histogram(
            Path(record["train_ids"]), allowed_values={0, 1, 2, 255}
        )
        train_histogram.update(train_counts)
        if train_counts[2] > 0:
            positive_frames[split] += 1
            hazard_sequences[split].add(sequence)
            train_mask = cv2.imread(str(record["train_ids"]), cv2.IMREAD_GRAYSCALE)
            if train_mask is None:
                raise ValueError(f"cannot decode train-id mask: {record['train_ids']}")
            hazard = (train_mask == 2).astype(np.uint8)
            y_coords, x_coords = np.nonzero(hazard)
            hazard_x_min = min(hazard_x_min, int(x_coords.min()))
            hazard_y_min = min(hazard_y_min, int(y_coords.min()))
            hazard_x_max = max(hazard_x_max, int(x_coords.max()))
            hazard_y_max = max(hazard_y_max, int(y_coords.max()))
            component_count, _, stats, _ = cv2.connectedComponentsWithStats(
                hazard, connectivity=8
            )
            for _x, _y, width, height, area in stats[1:component_count]:
                component_widths.append(int(width))
                component_heights.append(int(height))
                component_areas.append(int(area))
        elif has_source_object:
            non_hazard_object_only_frames[split] += 1
        if index % 100 == 0:
            print(f"audited {index}/{len(records)} masks", flush=True)

    overlap = sorted(key for key, splits in sequence_splits.items() if len(splits) > 1)
    if overlap:
        raise ValueError(f"sequence overlap between train/test: {overlap[:5]}")
    total_pixels = sum(train_histogram.values())
    evaluated_pixels = train_histogram[1] + train_histogram[2]
    ignored_pixels = train_histogram[0] + train_histogram[255]
    return {
        "schema": "lost-and-found-dataset-audit/1",
        "dataset": {
            "name": "LostAndFound",
            "task": "small road hazard semantic segmentation",
            "homepage_status": "legacy original download unavailable; audited mirror matches TFDS checksums",
            "mirror": "https://huggingface.co/datasets/iis-esslingen/LostAndFoundDataset",
            "license": "non-commercial research only; attribution required; redistribution prohibited",
            "commercial_use_eligible": False,
            "redistribution_eligible": False,
        },
        "annotation_archive": _archive_audit(archive_path),
        "labels_root": str(labels_root.resolve()),
        "frames": len(records),
        "split_frames": dict(sorted(split_counts.items())),
        "split_sequences": {
            split: len(per_split_sequences[split]) for split in sorted(per_split_sequences)
        },
        "sequence_overlap": overlap,
        "asset_sets_complete": True,
        "mask_shape": list(EXPECTED_SHAPE),
        "label_id_pixels": {str(key): value for key, value in sorted(label_histogram.items())},
        "train_id_semantics": {
            "0": "background or designated non-hazard object; excluded from hazard/free metrics",
            "1": "free",
            "2": "hazard",
            "255": "unlabeled/void; excluded from metrics",
        },
        "train_id_pixels": {str(key): value for key, value in sorted(train_histogram.items())},
        "hazard_positive_frames": dict(sorted(positive_frames.items())),
        "hazard_positive_sequences": {
            split: len(hazard_sequences[split]) for split in sorted(hazard_sequences)
        },
        "source_object_positive_frames": dict(sorted(source_object_frames.items())),
        "source_object_positive_sequences": {
            split: len(source_object_sequences[split])
            for split in sorted(source_object_sequences)
        },
        "non_hazard_object_only_frames": dict(
            sorted(non_hazard_object_only_frames.items())
        ),
        "hazard_pixels": train_histogram[2],
        "free_pixels": train_histogram[1],
        "ignored_pixels": ignored_pixels,
        "hazard_fraction_of_evaluated_pixels": (
            train_histogram[2] / evaluated_pixels if evaluated_pixels else 0.0
        ),
        "hazard_fraction_of_all_pixels": train_histogram[2] / total_pixels,
        "hazard_components": {
            "count": len(component_areas),
            "width_quantiles_pixels": integer_quantiles(component_widths),
            "height_quantiles_pixels": integer_quantiles(component_heights),
            "area_quantiles_pixels": integer_quantiles(component_areas),
            "fraction_max_dimension_below_8px_after_640_long_side": sum(
                max(width, height) * 640.0 / EXPECTED_SHAPE[1] < 8.0
                for width, height in zip(component_widths, component_heights)
            )
            / len(component_areas),
            "fraction_max_dimension_below_16px_after_640_long_side": sum(
                max(width, height) * 640.0 / EXPECTED_SHAPE[1] < 16.0
                for width, height in zip(component_widths, component_heights)
            )
            / len(component_areas),
        },
        "hazard_pixel_envelope_xyxy_inclusive": [
            hazard_x_min,
            hazard_y_min,
            hazard_x_max,
            hazard_y_max,
        ],
        "low_compute_rectangular_input_candidate": {
            "source_crop_xyxy": [0, 256, 2048, 1024],
            "output_size_wh": [1024, 384],
            "pixel_count_relative_to_640_square": 1024 * 384 / (640 * 640),
            "all_audited_hazard_pixels_inside_crop": hazard_y_min >= 256,
            "scope": "data-driven training candidate, not measured S100P performance",
        },
        "eligibility": {
            "research_training": True,
            "commercial_training_or_deployment": False,
            "target_vehicle_deployment": False,
            "motion_authorized": False,
            "reason": "Public road-hazard data is useful only for non-commercial research/domain diagnostics; target-vehicle validation, redundant ranging and S100P evidence remain absent.",
        },
        "count_note": (
            "The verified archive contains 2239 frames (1036 train, 1203 test), matching "
            "current TensorFlow Datasets split metadata. The paper/README's 2104 figure is "
            "reported separately from total archive frames; this report preserves the discrepancy "
            "and separately counts both hazard-positive and any-source-object-positive frames."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit LostAndFound labels and research-only eligibility.")
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.labels_root, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
