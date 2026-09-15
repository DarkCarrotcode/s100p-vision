#!/usr/bin/env python3
"""Prepare hash-bound public validation/holdout pairs for board HBM replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    normalized = value.replace("\\", "/")
    if len(normalized) > 2 and normalized[1:3] == ":/":
        mounted = Path(f"/mnt/{normalized[0].lower()}/{normalized[3:]}")
        if mounted.is_file():
            return mounted
    raise FileNotFoundError(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    images = args.output_dir / "images"
    masks = args.output_dir / "masks"
    images.mkdir()
    masks.mkdir()
    lock = json.loads(args.dataset_lock.read_text(encoding="utf-8"))
    if lock.get("schema") != "goose-leaf-semantic-dataset-lock/2":
        raise ValueError("unexpected dataset lock schema")
    if lock.get("sequence_overlap") or lock.get("train_holdout_overlap") or lock.get("validation_holdout_overlap"):
        raise ValueError("dataset sequence isolation is not clean")
    rows: list[dict[str, object]] = []
    seen_hashes: set[str] = set()
    for section in ("validation", "holdout"):
        section_rows = lock.get(section)
        if not isinstance(section_rows, list) or not section_rows:
            raise ValueError(f"dataset lock has no {section} rows")
        for section_index, source_row in enumerate(section_rows):
            source_image = local_path(str(source_row["image"]))
            source_mask = local_path(str(source_row["mask"]))
            image_hash = sha256(source_image)
            mask_hash = sha256(source_mask)
            if image_hash != source_row["image_sha256"] or mask_hash != source_row["mask_sha256"]:
                raise ValueError(f"source hash mismatch in {section} row {section_index}")
            if image_hash in seen_hashes:
                raise ValueError("image hash occurs in more than one public evaluation section")
            seen_hashes.add(image_hash)
            key = f"{section}_{section_index:03d}"
            image_name = key + source_image.suffix.lower()
            mask_name = key + source_mask.suffix.lower()
            image_output = images / image_name
            mask_output = masks / mask_name
            shutil.copyfile(source_image, image_output)
            shutil.copyfile(source_mask, mask_output)
            if sha256(image_output) != image_hash or sha256(mask_output) != mask_hash:
                raise RuntimeError("copied public evaluation pair failed hash verification")
            rows.append(
                {
                    "section": section,
                    "index": section_index,
                    "image": f"images/{image_name}",
                    "image_sha256": image_hash,
                    "mask": f"masks/{mask_name}",
                    "mask_sha256": mask_hash,
                    "sequence": source_row["sequence"],
                    "positive": bool(source_row["positive"]),
                }
            )
    manifest = {
        "schema": "cleaner.vision-leaf-hbm-public-eval-package/1.0",
        "claim_scope": "public validation and sequence holdout; not target-vehicle evidence",
        "source_dataset_lock": str(args.dataset_lock),
        "source_dataset_lock_sha256": sha256(args.dataset_lock),
        "leaf_id": int(lock["leaf_id"]),
        "sections": {
            "validation": sum(row["section"] == "validation" for row in rows),
            "holdout": sum(row["section"] == "holdout" for row in rows),
        },
        "rows": rows,
        "target_vehicle_accuracy_qualified": False,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"manifest": str(manifest_path), "rows": len(rows), "sha256": sha256(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
