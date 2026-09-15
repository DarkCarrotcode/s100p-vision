#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from tools.audit_yolo_obb_dataset import audit_dataset, sha256


def prepare(
    source_root: Path,
    source_audit_path: Path,
    output_root: Path,
    *,
    repository_commit: str,
) -> dict:
    source_root = source_root.resolve()
    source_audit_path = source_audit_path.resolve()
    output_root = output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_root}")
    expected = json.loads(source_audit_path.read_text(encoding="utf-8"))
    if expected.get("schema") != "sanitation-yolo-obb-dataset-audit/1":
        raise ValueError("source audit has an unsupported schema")
    if expected.get("repository_commit") != repository_commit:
        raise ValueError("source audit repository commit does not match")
    if expected.get("structural_audit_passed") is not True:
        raise ValueError("source structural audit did not pass")
    current, records = audit_dataset(
        source_root,
        repository_commit=repository_commit,
        near_duplicate_hamming_distance=int(
            expected["split_integrity"]["near_duplicate_hamming_threshold"]
        ),
    )
    if current["dataset_fingerprint_sha256"] != expected.get(
        "dataset_fingerprint_sha256"
    ):
        raise ValueError("source dataset fingerprint changed after audit")

    split_names = {"train": "train", "validation": "val", "test": "test"}
    output_root.mkdir(parents=True, exist_ok=True)
    counts = {
        split: {"images": 0, "litter_boxes": 0, "ignored_non_litter_boxes": 0}
        for split in split_names.values()
    }
    identity = hashlib.sha256()
    source_class_names = {
        int(index): name for index, name in current["class_names"].items()
    }
    hard_linked_images = 0
    copied_images = 0
    for record in records:
        output_split = split_names[record["split"]]
        image_directory = output_root / "images" / output_split
        label_directory = output_root / "labels" / output_split
        image_directory.mkdir(parents=True, exist_ok=True)
        label_directory.mkdir(parents=True, exist_ok=True)
        source_image = Path(record["image"])
        destination_image = image_directory / source_image.name
        if destination_image.exists():
            raise ValueError(f"duplicate output image name: {destination_image.name}")
        try:
            os.link(source_image, destination_image)
            hard_linked_images += 1
        except OSError:
            shutil.copy2(source_image, destination_image)
            copied_images += 1

        output_rows = []
        ignored = 0
        for class_id, points in record["labels"]:
            if source_class_names[class_id] != "cig_butt":
                ignored += 1
                continue
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            width, height = right - left, bottom - top
            output_rows.append(
                "0 "
                f"{(left + right) / 2.0:.9f} {(top + bottom) / 2.0:.9f} "
                f"{width:.9f} {height:.9f}"
            )
        label_path = label_directory / f"{source_image.stem}.txt"
        label_path.write_text(
            "\n".join(output_rows) + ("\n" if output_rows else ""), encoding="utf-8"
        )
        if sha256(source_image) != sha256(destination_image):
            raise ValueError(f"hard-linked image content mismatch: {source_image.name}")
        counts[output_split]["images"] += 1
        counts[output_split]["litter_boxes"] += len(output_rows)
        counts[output_split]["ignored_non_litter_boxes"] += ignored
        identity.update(json.dumps(
            [
                output_split,
                destination_image.relative_to(output_root).as_posix(),
                record["sha256"],
                sha256(label_path),
            ],
            separators=(",", ":"),
        ).encode("utf-8"))

    dataset_yaml = output_root / "dataset.yaml"
    dataset_yaml.write_text(
        "path: " + output_root.as_posix() + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: litter_cigarette_butt_candidate\n",
        encoding="utf-8",
    )
    report = {
        "schema": "cigwastenet-litter-detection-diagnostic/1",
        "source_dataset": str(source_root),
        "source_repository_commit": repository_commit,
        "source_dataset_fingerprint_sha256": current[
            "dataset_fingerprint_sha256"
        ],
        "source_audit": {
            "path": str(source_audit_path),
            "sha256": sha256(source_audit_path),
        },
        "dataset_yaml": {
            "path": str(dataset_yaml),
            "sha256": sha256(dataset_yaml),
        },
        "dataset_fingerprint_sha256": identity.hexdigest(),
        "conversion": "valid source OBB quadrilateral to enclosing axis-aligned YOLO box",
        "class_mapping": {
            "cig_butt": "litter_cigarette_butt_candidate",
            "non_cig_butt": "ignored/background (zero source annotations observed)",
        },
        "splits": counts,
        "hard_linked_images": hard_linked_images,
        "copied_images": copied_images,
        "training_role": "external_cross_domain_diagnostic_only",
        "semantic_training_eligible": False,
        "qualified_for_sanitation_leaf_training": False,
        "qualified_for_target_vehicle": False,
        "test_status": "reserved_until_one_time_cross_domain_diagnostic",
        "prohibited_use": [
            "fallen-leaf training",
            "instance-mask supervision",
            "direct promotion to sweepable litter without a surface/capacity gate",
            "target-vehicle acceptance",
        ],
    }
    report_path = output_root / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare hash-bound CigWasteNet OBBs for litter cross-domain diagnosis"
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-audit", required=True)
    parser.add_argument("--repository-commit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = prepare(
        Path(args.source),
        Path(args.source_audit),
        Path(args.output),
        repository_commit=args.repository_commit,
    )
    print(json.dumps({
        "dataset_fingerprint_sha256": report["dataset_fingerprint_sha256"],
        "splits": report["splits"],
        "semantic_training_eligible": report["semantic_training_eligible"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
