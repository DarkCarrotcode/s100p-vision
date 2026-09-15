from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil


SPLITS = {"training": "train", "validation": "val", "testing": "test"}


def normalized_box(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, box_w, box_h = bbox
    return (
        (x + box_w / 2.0) / width,
        (y + box_h / 2.0) / height,
        box_w / width,
        box_h / height,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert official RoLID-11K COCO splits to Ultralytics YOLO")
    parser.add_argument("--raw", required=True, help="Extracted RoLID-11K root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    raw = Path(args.raw).resolve()
    output = Path(args.output).resolve()
    image_index: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in raw.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.name in image_index:
            duplicates.add(path.name)
        image_index[path.name] = path
    if duplicates:
        raise SystemExit(f"Duplicate image basenames make annotations ambiguous: {sorted(duplicates)[:10]}")

    report = {
        "splits": {},
        "missing": [],
        "overlap_excluded": [],
        "duplicate_annotations_excluded": [],
        "source_images": len(image_index),
    }
    seen: set[str] = set()
    for source_name, target_name in SPLITS.items():
        annotation_path = raw / f"{source_name}.json"
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        annotations: dict[int, list[dict]] = defaultdict(list)
        for item in coco["annotations"]:
            annotations[int(item["image_id"])].append(item)
        image_dir = output / "images" / target_name
        label_dir = output / "labels" / target_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        instance_count = 0
        for image in coco["images"]:
            name = Path(image["file_name"]).name
            source = image_index.get(name)
            if source is None:
                report["missing"].append({"split": target_name, "file_name": name})
                continue
            if name in seen:
                report["overlap_excluded"].append({
                    "split": target_name,
                    "file_name": name,
                    "reason": "duplicate filename already retained in an earlier official split",
                })
                continue
            seen.add(name)
            shutil.copy2(source, image_dir / name)
            lines = []
            seen_lines: set[str] = set()
            for item in annotations[int(image["id"])]:
                if int(item.get("category_id", 1)) == 0:
                    continue
                box = normalized_box(item["bbox"], int(image["width"]), int(image["height"]))
                line = "0 " + " ".join(f"{value:.6f}" for value in box)
                if line in seen_lines:
                    report["duplicate_annotations_excluded"].append({
                        "split": target_name,
                        "file_name": name,
                        "annotation_id": item.get("id"),
                    })
                    continue
                seen_lines.add(line)
                lines.append(line)
                instance_count += 1
            (label_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        excluded_here = sum(1 for item in report["overlap_excluded"] if item["split"] == target_name)
        missing_here = sum(1 for item in report["missing"] if item["split"] == target_name)
        report["splits"][target_name] = {
            "images": len(coco["images"]),
            "converted_images": len(coco["images"]) - missing_here - excluded_here,
            "instances": instance_count,
        }

    dataset_yaml = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: litter\n"
    )
    (output / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    report["unique_converted_images"] = len(seen)
    (output / "conversion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["missing"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
