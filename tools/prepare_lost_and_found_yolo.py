from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from tools.audit_lost_and_found import discover_records, sequence_key, sha256_file


HAZARD_TRAIN_ID = 2
DEFAULT_CROP = (0, 256, 2048, 1024)
DEFAULT_OUTPUT_SIZE = (1024, 384)


def stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def split_official_train_sequences(
    records: list[dict[str, object]], validation_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    by_location: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record["split"] == "train":
            by_location[str(record["location"])].add(str(record["sequence"]))
    if not by_location:
        raise ValueError("official train split contains no sequences")
    train: set[str] = set()
    validation: set[str] = set()
    for location, sequences in sorted(by_location.items()):
        ranked = sorted(sequences, key=lambda value: stable_rank(value, seed))
        count = max(1, int(round(len(ranked) * validation_fraction)))
        if count >= len(ranked):
            raise ValueError(f"location cannot retain a training sequence: {location}")
        validation.update(ranked[:count])
        train.update(ranked[count:])
    if train & validation:
        raise AssertionError("internal sequence split overlap")
    return train, validation


def hazard_segments(binary: np.ndarray, simplify_pixels: float = 1.0) -> list[np.ndarray]:
    if binary.ndim != 2:
        raise ValueError("hazard mask must be two-dimensional")
    if simplify_pixels < 0:
        raise ValueError("simplify_pixels must be non-negative")
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    segments: list[tuple[int, np.ndarray]] = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])
        component = (components[y : y + height, x : x + width] == component_id).astype(
            np.uint8
        )
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            raise ValueError(f"component {component_id} has no contour")
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        contour += np.asarray([x, y], dtype=np.float64)
        if simplify_pixels and len(contour) >= 3:
            contour = cv2.approxPolyDP(
                contour.astype(np.float32), simplify_pixels, closed=True
            ).reshape(-1, 2).astype(np.float64)
        if len(contour) < 3 or abs(cv2.contourArea(contour.astype(np.float32))) < 1.0:
            contour = np.asarray(
                [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
                dtype=np.float64,
            )
        segments.append((area, contour))
    return [segment for _, segment in sorted(segments, key=lambda item: -item[0])]


def crop_segments(
    mask: np.ndarray, crop: tuple[int, int, int, int], simplify_pixels: float
) -> list[np.ndarray]:
    x0, y0, x1, y1 = crop
    if mask.shape != (1024, 2048):
        raise ValueError(f"unexpected LostAndFound mask shape: {mask.shape}")
    if not (0 <= x0 < x1 <= mask.shape[1] and 0 <= y0 < y1 <= mask.shape[0]):
        raise ValueError(f"crop is outside source image: {crop}")
    cropped = mask[y0:y1, x0:x1] == HAZARD_TRAIN_ID
    return hazard_segments(cropped, simplify_pixels=simplify_pixels)


def source_image_for(record: dict[str, object], images_root: Path) -> Path:
    label_path = Path(record["label_ids"])
    base = label_path.name.replace("_gtCoarse_labelIds.png", "_leftImg8bit.png")
    path = images_root / str(record["split"]) / str(record["location"]) / base
    if not path.is_file():
        flat_path = images_root / base
        if flat_path.is_file():
            path = flat_path
    if not path.is_file():
        split_flat_path = images_root / f"{record['split']}_flat" / base
        if split_flat_path.is_file():
            path = split_flat_path
    if not path.is_file():
        raise FileNotFoundError(f"missing LostAndFound image: {path}")
    if sequence_key(label_path.name) != sequence_key(
        base.replace("_leftImg8bit.png", "_gtCoarse_labelIds.png")
    ):
        raise AssertionError("image and label sequence identities differ")
    return path


def convert_record(
    record: dict[str, object],
    source_image: Path,
    output_image: Path,
    output_label: Path,
    crop: tuple[int, int, int, int],
    output_size: tuple[int, int],
    simplify_pixels: float,
) -> dict[str, object]:
    with Image.open(source_image) as handle:
        image = handle.convert("RGB")
        if image.size != (2048, 1024):
            raise ValueError(f"unexpected source image size: {source_image} has {image.size}")
        cropped = image.crop(crop).resize(output_size, Image.Resampling.LANCZOS)
        output_image.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(output_image, format="JPEG", quality=95, subsampling=0)
    mask = cv2.imread(str(record["train_ids"]), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"cannot decode train-id mask: {record['train_ids']}")
    segments = crop_segments(mask, crop, simplify_pixels)
    width = crop[2] - crop[0]
    height = crop[3] - crop[1]
    lines = []
    for segment in segments:
        normalized = np.clip(
            segment / np.asarray([width, height], dtype=np.float64), 0.0, 1.0
        )
        lines.append("0 " + " ".join(f"{value:.8f}" for value in normalized.reshape(-1)))
    output_label.parent.mkdir(parents=True, exist_ok=True)
    output_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "source_image": str(source_image.resolve()),
        "source_image_sha256": sha256_file(source_image),
        "source_mask": str(Path(record["train_ids"]).resolve()),
        "source_mask_sha256": sha256_file(Path(record["train_ids"])),
        "image": str(output_image.resolve()),
        "image_sha256": sha256_file(output_image),
        "label": str(output_label.resolve()),
        "label_sha256": sha256_file(output_label),
        "location": record["location"],
        "sequence": record["sequence"],
        "instances": len(segments),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a research-only, road-band LostAndFound YOLO segmentation dataset."
    )
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--images-root", required=True, type=Path)
    parser.add_argument("--label-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source-subset",
        choices=("train", "all"),
        default="all",
        help="Use train while official-test images are still unavailable; rerun all before test evaluation",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--simplify-pixels", type=float, default=1.0)
    parser.add_argument("--crop", type=int, nargs=4, default=DEFAULT_CROP)
    parser.add_argument("--output-size", type=int, nargs=2, default=DEFAULT_OUTPUT_SIZE)
    args = parser.parse_args()
    audit = json.loads(args.label_audit.read_text(encoding="utf-8"))
    if audit.get("schema") != "lost-and-found-dataset-audit/1":
        raise SystemExit("label audit schema is not LostAndFound")
    if audit.get("eligibility", {}).get("research_training") is not True:
        raise SystemExit("label audit does not authorize research training")
    if audit.get("eligibility", {}).get("commercial_training_or_deployment") is not False:
        raise SystemExit("commercial eligibility must remain false")
    if args.simplify_pixels < 0:
        raise SystemExit("simplify-pixels must be non-negative")
    crop = tuple(args.crop)
    output_size = tuple(args.output_size)
    if any(value <= 0 for value in output_size) or any(value % 32 for value in output_size):
        raise SystemExit("output-size dimensions must be positive multiples of 32")

    records = discover_records(args.labels_root.resolve())
    train_sequences, validation_sequences = split_official_train_sequences(
        records, args.validation_fraction, args.seed
    )
    split_records: dict[str, list[dict[str, object]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for record in records:
        if args.source_subset == "train" and record["split"] == "test":
            continue
        sequence = str(record["sequence"])
        if record["split"] == "test":
            split = "test"
        elif sequence in validation_sequences:
            split = "val"
        elif sequence in train_sequences:
            split = "train"
        else:
            raise AssertionError(f"unassigned official train sequence: {sequence}")
        split_records[split].append(record)

    output = args.output.resolve()
    converted: dict[str, dict[str, object]] = {}
    seen_source_hashes: dict[str, str] = {}
    for split, selected in split_records.items():
        rows = []
        for index, record in enumerate(selected, start=1):
            source_image = source_image_for(record, args.images_root.resolve())
            token = hashlib.sha256(
                f"{record['split']}:{record['location']}:{source_image.name}".encode("utf-8")
            ).hexdigest()[:16]
            image_out = output / "images" / split / f"laf_{token}.jpg"
            label_out = output / "labels" / split / f"laf_{token}.txt"
            row = convert_record(
                record,
                source_image,
                image_out,
                label_out,
                crop,
                output_size,
                args.simplify_pixels,
            )
            digest = str(row["source_image_sha256"])
            if digest in seen_source_hashes:
                raise ValueError(
                    f"source image duplicate across dataset: {source_image} and {seen_source_hashes[digest]}"
                )
            seen_source_hashes[digest] = str(source_image)
            rows.append(row)
            if index % 100 == 0:
                print(f"converted {split} {index}/{len(selected)}", flush=True)
        converted[split] = {
            "images": len(rows),
            "sequences": len({str(row["sequence"]) for row in rows}),
            "locations": len({str(row["location"]) for row in rows}),
            "positive_images": sum(int(int(row["instances"]) > 0) for row in rows),
            "instances": sum(int(row["instances"]) for row in rows),
            "records": rows,
        }

    sequence_sets = {
        split: {str(row["sequence"]) for row in info["records"]}
        for split, info in converted.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if sequence_sets[left] & sequence_sets[right]:
            raise ValueError(f"sequence overlap between {left} and {right}")
    yaml_text = (
        f"path: {output.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: road_hazard\n"
    )
    (output / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    report = {
        "schema": "lost-and-found-yolo-conversion/1",
        "source": "LostAndFound; non-commercial research only; redistribution prohibited",
        "label_audit": str(args.label_audit.resolve()),
        "label_audit_sha256": sha256_file(args.label_audit),
        "seed": args.seed,
        "validation_fraction_within_official_train": args.validation_fraction,
        "source_subset": args.source_subset,
        "crop_xyxy": list(crop),
        "output_size_wh": list(output_size),
        "simplify_pixels_at_source_resolution": args.simplify_pixels,
        "splits": converted,
        "cross_split_sequence_overlap": [],
        "cross_split_image_sha_overlap": [],
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
        "warning": (
            "All source and cropped images remain subject to the LostAndFound license. "
            "This derived dataset must not be redistributed or used for commercial purposes. "
            "Visible fallen leaves and other sanitation targets are not annotated as road_hazard; "
            "never treat these images as exhaustive negative labels for a shared litter/leaf head."
        ),
        "official_test_complete": args.source_subset == "all",
        "cross_task_negative_risk": {
            "leaf_or_litter_exhaustively_annotated": False,
            "safe_use": "standalone binary road-hazard research head",
            "prohibited_use": "shared litter/leaf training that treats absent sanitation labels as background",
        },
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "schema": report["schema"],
                "splits": {
                    split: {key: value for key, value in info.items() if key != "records"}
                    for split, info in converted.items()
                },
                "commercial_training_or_deployment_eligible": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
