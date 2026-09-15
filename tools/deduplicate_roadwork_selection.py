from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import zlib


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize(records: list[dict], original: dict) -> dict:
    classes: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    cities: Counter[str] = Counter()
    groups: Counter[str] = Counter()
    features: set[str] = set()
    for record in records:
        classes.update(record.get("class_counts", {}))
        roles.update(record.get("role_counts", {}))
        cities[str(record.get("city", ""))] += 1
        groups[str(record["group"])] += 1
        features.update(record.get("features", []))
    original_features = {
        feature for record in original["records"] for feature in record.get("features", [])
    }
    return {
        **{key: value for key, value in original.items() if key != "records"},
        "selected_images": len(records),
        "selected_groups": len(groups),
        "actual_max_images_per_group": max(groups.values(), default=0),
        "selected_cities": dict(sorted(cities.items())),
        "class_instances": dict(sorted(classes.items())),
        "role_instances": dict(sorted(roles.items())),
        "uncovered_features": sorted(original_features - features),
        "records": records,
    }


def deduplicate_selection(
    selection_report_path: Path,
    extraction_report_path: Path,
    source_images: Path,
    output: Path,
) -> dict:
    selection_report_path = selection_report_path.resolve()
    extraction_report_path = extraction_report_path.resolve()
    source_images = source_images.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    selection = json.loads(selection_report_path.read_text(encoding="utf-8"))
    extraction = json.loads(extraction_report_path.read_text(encoding="utf-8"))
    if selection.get("schema") not in {
        "roadwork-obstacle-subset-selection/1",
        "roadwork-obstacle-subset-selection/2",
    }:
        raise ValueError("source selection schema is not supported")
    if extraction.get("schema") != "remote-zip-selective-extraction/1":
        raise ValueError("source extraction schema is not supported")
    if extraction.get("complete") is not True:
        raise ValueError("source extraction report is incomplete")
    extraction_records = extraction.get("records", [])
    if extraction.get("completed_members") != len(extraction_records):
        raise ValueError("source extraction completed count differs from records")
    by_filename: dict[str, dict] = {}
    for record in extraction_records:
        filename = PurePosixPath(str(record["member"])).name
        if filename in by_filename:
            raise ValueError(f"duplicate extraction basename: {filename}")
        by_filename[filename] = record

    split_records = {
        split: [dict(record) for record in selection["splits"][split]["records"]]
        for split in ("train", "val")
    }
    selected_filenames = [
        record["filename"] for split in ("train", "val") for record in split_records[split]
    ]
    if len(selected_filenames) != selection.get("total_selected_images"):
        raise ValueError("selection total differs from split records")
    if set(selected_filenames) != set(by_filename):
        raise ValueError("source selection and extraction member sets differ")

    validation_hashes: dict[str, str] = {}
    for record in split_records["val"]:
        digest = str(by_filename[record["filename"]]["sha256"])
        if digest in validation_hashes:
            raise ValueError(
                "frozen validation contains duplicate image content: "
                f"{validation_hashes[digest]} and {record['filename']}"
            )
        validation_hashes[digest] = record["filename"]

    kept_train = []
    kept_hashes = dict(validation_hashes)
    duplicates = []
    for record in split_records["train"]:
        digest = str(by_filename[record["filename"]]["sha256"])
        if digest in kept_hashes:
            duplicates.append({
                "sha256": digest,
                "kept_filename": kept_hashes[digest],
                "dropped_filename": record["filename"],
                "dropped_group": record["group"],
            })
            continue
        kept_hashes[digest] = record["filename"]
        kept_train.append(record)
    kept = {"train": kept_train, "val": split_records["val"]}
    if not kept_train:
        raise ValueError("content deduplication removed all training images")

    output.mkdir(parents=True, exist_ok=True)
    image_output = output / "images"
    image_output.mkdir()
    new_extraction_records = []
    storage: Counter[str] = Counter()
    for split in ("train", "val"):
        for record in kept[split]:
            filename = record["filename"]
            source = source_images / filename
            evidence = by_filename[filename]
            data = source.read_bytes()
            if len(data) != int(evidence["size_bytes"]):
                raise ValueError(f"source image size drift: {source}")
            if hashlib.sha256(data).hexdigest() != evidence["sha256"]:
                raise ValueError(f"source image SHA-256 drift: {source}")
            if f"{zlib.crc32(data) & 0xFFFFFFFF:08x}" != evidence["crc32"]:
                raise ValueError(f"source image CRC-32 drift: {source}")
            destination = image_output / filename
            try:
                os.link(source, destination)
                storage_type = "hardlink"
            except OSError:
                shutil.copy2(source, destination)
                storage_type = "copy"
            storage[storage_type] += 1
            new_record = dict(evidence)
            new_record["output"] = str(destination)
            new_record["http"] = {
                "source": f"content_deduplicated_{storage_type}",
                "attempts": 0,
            }
            new_extraction_records.append(new_record)

    report = {
        **selection,
        "schema": "roadwork-obstacle-subset-selection/3",
        "requested_images": {
            "train": len(kept["train"]),
            "val": len(kept["val"]),
        },
        "source_selection_report": str(selection_report_path),
        "source_selection_report_sha256": sha256_file(selection_report_path),
        "source_extraction_report": str(extraction_report_path),
        "source_extraction_report_sha256": sha256_file(extraction_report_path),
        "content_deduplication": {
            "policy": (
                "Validation is immutable and takes precedence. Train keeps the first record in "
                "source selection order for each SHA-256 not present in validation."
            ),
            "dropped_train_images": len(duplicates),
            "duplicates": duplicates,
            "remaining_cross_split_sha256_overlap": 0,
            "remaining_within_split_sha256_duplicates": {"train": 0, "val": 0},
        },
        "splits": {
            split: _summarize(kept[split], selection["splits"][split])
            for split in ("train", "val")
        },
        "total_selected_images": len(kept["train"]) + len(kept["val"]),
        "target_vehicle_deployment_eligible": False,
    }
    for split in ("train", "val"):
        filenames = [record["filename"] for record in kept[split]]
        (output / f"{split}_filenames.txt").write_text(
            "\n".join(filenames) + "\n", encoding="utf-8"
        )
        (output / f"{split}_members.txt").write_text(
            "\n".join(f"images/{filename}" for filename in filenames) + "\n",
            encoding="utf-8",
        )
    all_filenames = [
        record["filename"] for split in ("train", "val") for record in kept[split]
    ]
    (output / "all_filenames.txt").write_text("\n".join(all_filenames) + "\n", encoding="utf-8")
    (output / "all_members.txt").write_text(
        "\n".join(f"images/{filename}" for filename in all_filenames) + "\n",
        encoding="utf-8",
    )
    _write_json(output / "selection_report.json", report)
    filtered_extraction = {
        **{key: value for key, value in extraction.items() if key != "records"},
        "requested_members": len(new_extraction_records),
        "workers": 0,
        "complete": True,
        "completed_members": len(new_extraction_records),
        "records": new_extraction_records,
        "error": None,
        "source_extraction_report": str(extraction_report_path),
        "source_extraction_report_sha256": sha256_file(extraction_report_path),
        "materialization_storage": dict(sorted(storage.items())),
    }
    _write_json(output / "extraction_report.json", filtered_extraction)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove content-duplicate ROADWork train records after verified extraction"
    )
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--extraction-report", required=True, type=Path)
    parser.add_argument("--source-images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = deduplicate_selection(
        args.selection_report, args.extraction_report, args.source_images, args.output
    )
    print(json.dumps({
        "train_images": report["splits"]["train"]["selected_images"],
        "validation_images": report["splits"]["val"]["selected_images"],
        "dropped_train_images": report["content_deduplication"]["dropped_train_images"],
        "target_vehicle_deployment_eligible": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
