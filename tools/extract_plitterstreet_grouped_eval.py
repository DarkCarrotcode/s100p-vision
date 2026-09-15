from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any
import zlib

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.prepare_plitterstreet_grouped_coco import polygon_area


SPLITS = ("val", "test")
CANDIDATE_LITTER = {"Plastic", "Pile", "Face mask"}
EXCLUDED_FROM_LITTER = {"Trash bin"}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def choose_one_per_group(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Choose a deterministic label-agnostic frame from every capture group."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in dataset["images"]:
        group = str(image.get("capture_group") or "")
        if not group:
            raise ValueError("grouped COCO image lacks capture_group")
        grouped[group].append(image)
    selected = []
    for group, images in sorted(grouped.items()):
        selected.append(min(
            images,
            key=lambda item: hashlib.sha256(
                f"{group}\0{item['file_name']}".encode("utf-8")
            ).hexdigest(),
        ))
    return selected


def candidate_annotations(
    annotations: list[dict[str, Any]], categories: dict[int, str],
) -> list[dict[str, Any]]:
    return [
        annotation for annotation in annotations
        if categories[int(annotation["category_id"])] in CANDIDATE_LITTER
    ]


def yolo_detection_line(annotation: dict[str, Any], width: int, height: int) -> str:
    x, y, box_width, box_height = (float(value) for value in annotation["bbox"])
    cx = (x + box_width / 2.0) / width
    cy = (y + box_height / 2.0) / height
    return f"0 {cx:.9f} {cy:.9f} {box_width / width:.9f} {box_height / height:.9f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract one CRC-checked pLitterStreet frame per V4 capture group for "
            "a leakage-free public cross-domain detector audit"
        )
    )
    parser.add_argument("--annotations-root", required=True, type=Path)
    parser.add_argument("--images-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable evaluation subset: {output}")
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True, exist_ok=False)
        (output / "labels" / split).mkdir(parents=True, exist_ok=False)

    try:
        from remotezip import RemoteZip
    except ImportError as error:
        raise SystemExit("remotezip is required") from error

    selected_by_split: dict[str, list[dict[str, Any]]] = {}
    datasets: dict[str, dict[str, Any]] = {}
    annotations_by_split_image: dict[str, dict[int, list[dict[str, Any]]]] = {}
    categories_by_split: dict[str, dict[int, str]] = {}
    source_files: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        path = (args.annotations_root / f"annotations_{split}.json").resolve()
        payload = path.read_bytes()
        dataset = json.loads(payload)
        datasets[split] = dataset
        categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
        if set(categories.values()) != CANDIDATE_LITTER | EXCLUDED_FROM_LITTER:
            raise ValueError(f"unexpected pLitterStreet categories in {split}: {categories}")
        categories_by_split[split] = categories
        by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in dataset["annotations"]:
            by_image[int(annotation["image_id"])].append(annotation)
        annotations_by_split_image[split] = by_image
        selected_by_split[split] = choose_one_per_group(dataset)
        source_files[split] = {"path": str(path), "sha256": sha256_bytes(payload)}

    records: list[dict[str, Any]] = []
    with RemoteZip(args.images_url) as archive:
        info_by_name = {item.filename: item for item in archive.infolist()}
        for split in SPLITS:
            categories = categories_by_split[split]
            by_image = annotations_by_split_image[split]
            for image_record in selected_by_split[split]:
                image_id = int(image_record["id"])
                file_name = str(image_record["file_name"])
                member = f"images/{file_name}"
                if member not in info_by_name:
                    raise ValueError(f"annotation image is absent from remote ZIP: {member}")
                payload = archive.read(member)
                info = info_by_name[member]
                crc32 = zlib.crc32(payload) & 0xFFFFFFFF
                if crc32 != info.CRC:
                    raise ValueError(f"CRC mismatch for {member}")
                with Image.open(io.BytesIO(payload)) as decoded:
                    decoded.load()
                    size = decoded.size
                expected_size = (int(image_record["width"]), int(image_record["height"]))
                if size != expected_size:
                    raise ValueError(f"dimension mismatch for {member}: {size} != {expected_size}")

                destination = output / "images" / split / file_name
                destination.write_bytes(payload)
                annotations = by_image[image_id]
                candidate = candidate_annotations(annotations, categories)
                lines = [
                    yolo_detection_line(annotation, size[0], size[1])
                    for annotation in candidate
                ]
                (output / "labels" / split / f"{destination.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                category_counts = Counter(
                    categories[int(annotation["category_id"])] for annotation in annotations
                )
                records.append({
                    "split": split,
                    "image_id": image_id,
                    "file_name": file_name,
                    "capture_group": image_record["capture_group"],
                    "source_domain": image_record.get("source_domain"),
                    "remote_member": member,
                    "remote_crc32": f"{info.CRC:08x}",
                    "downloaded_crc32": f"{crc32:08x}",
                    "payload_sha256": sha256_bytes(payload),
                    "width": size[0],
                    "height": size[1],
                    "all_annotation_count": len(annotations),
                    "candidate_litter_count": len(candidate),
                    "excluded_trash_bin_count": category_counts.get("Trash bin", 0),
                    "category_counts": dict(sorted(category_counts.items())),
                    "candidate_polygon_area_px2": sum(
                        sum(polygon_area(polygon) for polygon in annotation["segmentation"])
                        for annotation in candidate
                    ),
                })

    dataset_yaml = (
        f"path: {output.as_posix()}\n"
        "train: images/val\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: litter\n"
    )
    (output / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")

    split_reports = {}
    for split in SPLITS:
        split_records = [record for record in records if record["split"] == split]
        split_reports[split] = {
            "images": len(split_records),
            "capture_groups": len({record["capture_group"] for record in split_records}),
            "candidate_litter_instances": sum(
                record["candidate_litter_count"] for record in split_records
            ),
            "trash_bin_instances_excluded": sum(
                record["excluded_trash_bin_count"] for record in split_records
            ),
            "candidate_empty_images": sum(
                record["candidate_litter_count"] == 0 for record in split_records
            ),
            "category_counts": dict(sorted(sum(
                (Counter(record["category_counts"]) for record in split_records), Counter()
            ).items())),
        }
    val_groups = {record["capture_group"] for record in records if record["split"] == "val"}
    test_groups = {record["capture_group"] for record in records if record["split"] == "test"}
    report = {
        "schema": "plitterstreet-grouped-evaluation-subset/1",
        "source_files": source_files,
        "source_images_url": args.images_url,
        "selection": (
            "Exactly one deterministic frame per capture_group from the grouped V4 validation "
            "and test splits. Selection hashes group and file name and is label-agnostic."
        ),
        "class_policy": {
            "Plastic": "candidate litter",
            "Face mask": "candidate litter",
            "Pile": "candidate perception target only; never implies autonomous cleaning",
            "Trash bin": "excluded from litter ground truth; map as static obstacle",
        },
        "splits": split_reports,
        "capture_group_overlap": len(val_groups & test_groups),
        "all_crc_match": all(
            record["remote_crc32"] == record["downloaded_crc32"] for record in records
        ),
        "all_payload_hashes_unique": len({record["payload_sha256"] for record in records}) == len(records),
        "dataset_yaml": "dataset.yaml",
        "records": records,
        "scope_warning": (
            "This is a label-agnostic, sequence-independent public-data audit subset, not a random "
            "frame estimate, target-vehicle acceptance set, or authorization to auto-clean Pile."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
