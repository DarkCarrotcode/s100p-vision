from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import zlib

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


COLORS = {
    "Plastic": (255, 205, 0),
    "Pile": (255, 80, 60),
    "Face mask": (60, 180, 255),
    "Trash bin": (180, 80, 230),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def capture_group(image: dict) -> str:
    path = PurePosixPath(str(image.get("path") or image["file_name"]).replace("\\", "/"))
    parent = path.parent
    if parent.name.upper() == "FPN":
        parent = parent.parent
    return str(parent)


def annotation_valid(annotation: dict, image: dict) -> bool:
    bbox = annotation.get("bbox")
    segmentation = annotation.get("segmentation")
    if not isinstance(bbox, list) or len(bbox) != 4 or not segmentation:
        return False
    try:
        x, y, width, height = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return False
    return (
        x >= 0.0 and y >= 0.0 and width > 0.0 and height > 0.0
        and x + width <= float(image["width"]) + 1e-6
        and y + height <= float(image["height"]) + 1e-6
    )


def choose_samples(split_paths: dict[str, Path]) -> list[dict]:
    chosen: list[dict] = []
    used_groups: set[str] = set()
    for split, path in split_paths.items():
        dataset = json.loads(path.read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
        images = {int(item["id"]): item for item in dataset["images"]}
        by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in dataset["annotations"]:
            by_image[int(annotation["image_id"])].append(annotation)
        for category_name in ("Plastic", "Pile", "Face mask", "Trash bin"):
            category_id = next(key for key, value in categories.items() if value == category_name)
            candidates = []
            for image_id, annotations in by_image.items():
                image = images[image_id]
                if any(
                    int(annotation["category_id"]) == category_id
                    and annotation_valid(annotation, image)
                    for annotation in annotations
                ):
                    candidates.append((capture_group(image), str(image["file_name"]), image, annotations))
            candidates.sort(key=lambda item: hashlib.sha256(item[1].encode()).hexdigest())
            selected = next(
                (item for item in candidates if item[0] not in used_groups),
                candidates[0],
            )
            group, _, image, annotations = selected
            used_groups.add(group)
            chosen.append({
                "split": split,
                "focus_category": category_name,
                "image": image,
                "annotations": annotations,
                "categories": categories,
                "capture_group": group,
            })
    return chosen


def draw_overlay(image: Image.Image, sample: dict) -> Image.Image:
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for annotation in sample["annotations"]:
        category = sample["categories"][int(annotation["category_id"])]
        color = COLORS.get(category, (255, 255, 255))
        segmentation = annotation.get("segmentation") or []
        for polygon in segmentation:
            if isinstance(polygon, list) and len(polygon) >= 6 and len(polygon) % 2 == 0:
                points = list(zip(polygon[0::2], polygon[1::2]))
                draw.line([*points, points[0]], fill=color, width=max(2, overlay.width // 640))
        bbox = annotation.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, width, height = (float(value) for value in bbox)
            draw.rectangle((x, y, x + width, y + height), outline=color, width=max(2, overlay.width // 640))
            draw.text((x, max(0.0, y - 13.0)), category, fill=color, font=ImageFont.load_default())
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CRC-checked HTTP Range sample of pLitterStreet for semantic review"
    )
    parser.add_argument("--annotations-root", required=True, type=Path)
    parser.add_argument("--images-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable audit sample: {output}")
    output.mkdir(parents=True)

    try:
        from remotezip import RemoteZip
    except ImportError as error:
        raise SystemExit("remotezip is required") from error

    split_paths = {
        split: args.annotations_root / f"annotations_{split}.json"
        for split in ("train", "val", "test")
    }
    samples = choose_samples(split_paths)
    records = []
    panels: list[Image.Image] = []
    with RemoteZip(args.images_url) as archive:
        info_by_name = {item.filename: item for item in archive.infolist()}
        for index, sample in enumerate(samples):
            member = f"images/{sample['image']['file_name']}"
            if member not in info_by_name:
                raise ValueError(f"annotation image is absent from remote ZIP: {member}")
            payload = archive.read(member)
            info = info_by_name[member]
            crc32 = zlib.crc32(payload) & 0xFFFFFFFF
            if crc32 != info.CRC:
                raise ValueError(f"CRC mismatch for {member}")
            image = Image.open(io.BytesIO(payload)).convert("RGB")
            expected_size = (int(sample["image"]["width"]), int(sample["image"]["height"]))
            if image.size != expected_size:
                raise ValueError(f"dimension mismatch for {member}: {image.size} != {expected_size}")
            stem = f"{index:02d}_{sample['split']}_{sample['focus_category'].replace(' ', '_')}"
            image_path = output / f"{stem}.jpg"
            overlay_path = output / f"{stem}_overlay.jpg"
            image.save(image_path, quality=95)
            overlay = draw_overlay(image, sample)
            overlay.save(overlay_path, quality=95)

            panel = Image.new("RGB", (480, 300), "white")
            thumbnail = ImageOps.contain(overlay, (480, 270), Image.Resampling.LANCZOS)
            panel.paste(thumbnail, ((480 - thumbnail.width) // 2, 25))
            ImageDraw.Draw(panel).text(
                (5, 5), f"{index:02d} {sample['split']} / {sample['focus_category']}",
                fill="black", font=ImageFont.load_default(),
            )
            panels.append(panel)
            records.append({
                "sample_id": stem,
                "split": sample["split"],
                "focus_category": sample["focus_category"],
                "source_file_name": sample["image"]["file_name"],
                "source_path": sample["image"].get("path"),
                "capture_group": sample["capture_group"],
                "remote_member": member,
                "remote_crc32": f"{info.CRC:08x}",
                "downloaded_crc32": f"{crc32:08x}",
                "payload_sha256": sha256_bytes(payload),
                "width": image.width,
                "height": image.height,
                "annotation_count": len(sample["annotations"]),
                "category_counts": dict(sorted(defaultdict(int, {
                    category: sum(
                        sample["categories"][int(annotation["category_id"])] == category
                        for annotation in sample["annotations"]
                    )
                    for category in set(sample["categories"].values())
                }).items())),
                "all_annotations_have_segmentation": all(
                    bool(annotation.get("segmentation")) for annotation in sample["annotations"]
                ),
                "local_image": image_path.name,
                "local_overlay": overlay_path.name,
            })

    columns = 3
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 480, rows * 300), (230, 230, 230))
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % columns) * 480, (index // columns) * 300))
    sheet.save(output / "contact_sheet.jpg", quality=95)

    report = {
        "schema": "plitterstreet-range-audit-sample/1",
        "source": {
            "record": "https://zenodo.org/records/8288500",
            "images_url": args.images_url,
            "selection": "one deterministic, capture-group-diverse image per split and published 4-class category",
        },
        "sample_count": len(records),
        "unique_capture_groups": len({record["capture_group"] for record in records}),
        "all_crc_match": all(
            record["remote_crc32"] == record["downloaded_crc32"] for record in records
        ),
        "samples": records,
        "scope": (
            "Small deterministic visual-semantic audit sample obtained by HTTP Range. "
            "It does not qualify the full dataset, its license, its published split, or target-vehicle accuracy."
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
