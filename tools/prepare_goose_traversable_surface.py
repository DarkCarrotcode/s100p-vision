from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.prepare_goose_leaf_yolo import pairs_below


GENERIC_TRAVERSABLE_LABELS = {
    3: "cobble",
    7: "bikeway",
    9: "pedestrian_crossing",
    11: "road_marking",
    21: "sidewalk",
    23: "asphalt",
    24: "gravel",
    31: "soil",
}

# A road sweeper must not infer that loose construction soil or gravel is a
# safe, sweepable lane merely because an off-road robot can traverse it. Leaf
# polygons are intentionally excluded too: the runtime estimates their hidden
# support from a visible context ring outside the occluding patch.
SWEEPABLE_HARDSCAPE_CONTEXT_LABELS = {
    3: "cobble",
    7: "bikeway",
    9: "pedestrian_crossing",
    11: "road_marking",
    21: "sidewalk",
    23: "asphalt",
}

SURFACE_POLICIES = {
    "generic_traversable": GENERIC_TRAVERSABLE_LABELS,
    "sweepable_hardscape_context": SWEEPABLE_HARDSCAPE_CONTEXT_LABELS,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _convert_split(
    roots: list[Path], output: Path, split: str, labels: dict[int, str]
) -> dict:
    mask_root = output / "masks" / split
    records = []
    positive_pixels = 0
    total_pixels = 0
    source_class_pixels: dict[str, int] = {
        name: 0 for name in labels.values()
    }
    seen_images: set[str] = set()
    for root_index, root in enumerate(roots):
        for image_path, source_mask_path in pairs_below(root):
            image_sha256 = _sha256(image_path)
            if image_sha256 in seen_images:
                raise ValueError(f"duplicate image content inside {split}: {image_path}")
            seen_images.add(image_sha256)
            with Image.open(image_path) as handle:
                image_size = handle.size
                handle.verify()
            with Image.open(source_mask_path) as handle:
                source = np.asarray(handle)
            if source.ndim != 2:
                raise ValueError(f"GOOSE label-id mask must be grayscale: {source_mask_path}")
            if image_size != (source.shape[1], source.shape[0]):
                raise ValueError(f"image/mask size mismatch: {image_path}, {source_mask_path}")
            for label_id, label_name in labels.items():
                source_class_pixels[label_name] += int(np.count_nonzero(source == label_id))
            binary = np.isin(source, tuple(labels)).astype(np.uint8)
            sequence = image_path.parent.name
            token = hashlib.sha256(
                f"{root_index}:{sequence}:{image_path.name}".encode("utf-8")
            ).hexdigest()[:16]
            mask_path = mask_root / sequence / f"{token}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(binary, mode="L").save(mask_path)
            count = int(np.count_nonzero(binary))
            positive_pixels += count
            total_pixels += int(binary.size)
            records.append({
                "source_image": str(image_path.resolve()),
                "source_image_sha256": image_sha256,
                "source_label_id_mask": str(source_mask_path.resolve()),
                "source_label_id_mask_sha256": _sha256(source_mask_path),
                "source_mask": str(mask_path.resolve()),
                "source_mask_sha256": _sha256(mask_path),
                "sequence": sequence,
                "positive_pixels": count,
                "pixels": int(binary.size),
            })
    if not records:
        raise ValueError(f"no GOOSE pairs found for {split}")
    return {
        "images": len(records),
        "sequences": sorted({row["sequence"] for row in records}),
        "positive_pixels": positive_pixels,
        "pixels": total_pixels,
        "positive_fraction": positive_pixels / total_pixels,
        "source_class_pixels": source_class_pixels,
        "records": records,
    }


def prepare(
    train_roots: list[Path], validation_roots: list[Path], output: Path,
    *, policy: str = "generic_traversable",
) -> dict:
    if policy not in SURFACE_POLICIES:
        raise ValueError(f"unknown surface policy: {policy}")
    labels = SURFACE_POLICIES[policy]
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite surface dataset: {output}")
    output.mkdir(parents=True)
    train = _convert_split([path.resolve() for path in train_roots], output, "train", labels)
    validation = _convert_split(
        [path.resolve() for path in validation_roots], output, "validation", labels
    )
    sequence_overlap = sorted(set(train["sequences"]) & set(validation["sequences"]))
    train_hashes = {row["source_image_sha256"] for row in train["records"]}
    validation_hashes = {
        row["source_image_sha256"] for row in validation["records"]
    }
    content_overlap = sorted(train_hashes & validation_hashes)
    if sequence_overlap or content_overlap:
        raise ValueError(
            f"train/validation leakage: sequences={sequence_overlap}, images={len(content_overlap)}"
        )
    report = {
        "schema": "goose-traversable-surface-dataset/1",
        "evidence_scope": "public_goose_surface_diagnostic",
        "qualified_for_target_vehicle": False,
        # Compatibility field consumed by the binary LR-ASPP trainer.
        "leaf_id": 1,
        "semantic_role": "traversable_surface",
        "surface_policy": policy,
        "source_license": "GOOSE CC BY-SA 4.0",
        "class_policy": {
            "positive_traversable_label_ids": {
                str(key): value for key, value in labels.items()
            },
            "negative_policy": (
                "Every other GOOSE label is conservatively negative for this policy. "
                "For sweepable_hardscape_context this explicitly includes soil, gravel, "
                "vegetation, obstacles and leaf pixels; leaf support is sampled outside "
                "the occluding polygon rather than inside it."
            ),
            "output_values": {"nontraversable": 0, "traversable": 1},
        },
        "train_roots": [str(path.resolve()) for path in train_roots],
        "validation_roots": [str(path.resolve()) for path in validation_roots],
        "sequence_overlap": sequence_overlap,
        "content_sha256_overlap": content_overlap,
        "train": train,
        "validation": validation,
        "limitations": [
            "GOOSE is public off-road robot imagery, not the target sanitation vehicle.",
            "The action-oriented traversable grouping is a project policy, not an official GOOSE binary task.",
            "Undefined pixels are conservatively negative rather than ignored; this may reduce traversable recall.",
            "This dataset may validate software/model behavior but cannot qualify target-vehicle motion.",
        ],
    }
    report_path = output / "conversion_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "schema": report["schema"],
        "train": {key: value for key, value in train.items() if key != "records"},
        "validation": {
            key: value for key, value in validation.items() if key != "records"
        },
        "sequence_overlap": sequence_overlap,
        "content_sha256_overlap": len(content_overlap),
        "report": str(report_path),
        "report_sha256": _sha256(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a conservative binary traversable-surface dataset from GOOSE label-id masks"
    )
    parser.add_argument("--train-root", action="append", required=True)
    parser.add_argument("--validation-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--policy", choices=tuple(SURFACE_POLICIES), default="generic_traversable"
    )
    args = parser.parse_args()
    prepare(
        [Path(value) for value in args.train_root],
        [Path(value) for value in args.validation_root],
        Path(args.output),
        policy=args.policy,
    )


if __name__ == "__main__":
    main()
