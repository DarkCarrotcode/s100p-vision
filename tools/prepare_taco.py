from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil


CLASS_GROUPS = {
    "plastic": {"Bottle", "Bottle cap", "Cup", "Lid", "Plastic bag & wrapper", "Plastic container", "Plastic glooves", "Plastic utensils", "Straw"},
    "paper": {"Carton", "Paper", "Paper bag", "Paper cup"},
    "metal_glass": {"Aluminium foil", "Can", "Glass bottle", "Metal", "Pop tab", "Broken glass"},
    "organic": {"Food waste"},
    "bulky_other": {"Battery", "Blister pack", "Cigarette", "Other", "Rope & strings", "Shoe", "Squeezable tube", "Styrofoam piece", "Unlabeled litter"},
}
CLASS_NAMES = ["leaf", "plastic", "paper", "metal_glass", "organic", "bulky_other"]


def group_name(category: dict) -> str:
    candidates = {category.get("name", ""), category.get("supercategory", "")}
    for output, members in CLASS_GROUPS.items():
        if candidates & members:
            return output
    return "bulky_other"


def assign_group_splits(images: list[dict]) -> dict[str, str]:
    """Assign whole capture batches while keeping split sizes near 75/15/10."""
    group_counts: dict[str, int] = defaultdict(int)
    for image in images:
        path = Path(image["file_name"])
        group = path.parts[0] if len(path.parts) > 1 else path.stem
        group_counts[group] += 1
    total = sum(group_counts.values())
    targets = {"train": total * 0.75, "val": total * 0.15, "test": total * 0.10}
    assigned = {name: 0 for name in targets}
    mapping = {}
    # Deterministic hash order breaks equal-size ties without depending on the
    # JSON ordering. Choosing the lowest fill ratio yields 11/2/2-ish batches.
    groups = sorted(group_counts, key=lambda name: (-group_counts[name], hashlib.sha1(name.encode()).hexdigest()))
    for group in groups:
        split = min(targets, key=lambda name: (assigned[name] / targets[name], name))
        mapping[group] = split
        assigned[split] += group_counts[group]
    return mapping


def normalize_box(bbox: list[float], width: int, height: int) -> list[float]:
    x, y, w, h = bbox
    return [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]


def convert(args: argparse.Namespace) -> dict:
    with open(args.annotations, "r", encoding="utf-8") as stream:
        coco = json.load(stream)
    images = {item["id"]: item for item in coco["images"]}
    group_splits = assign_group_splits(list(images.values()))
    categories = {item["id"]: item for item in coco["categories"]}
    annotations = defaultdict(list)
    for item in coco["annotations"]:
        annotations[item["image_id"]].append(item)
    destination = Path(args.output)
    class_names = ["litter"] if args.taxonomy == "binary" else CLASS_NAMES
    counts = defaultdict(int)
    missing = 0
    for image_id, image in images.items():
        source = Path(args.images_root) / image["file_name"]
        if not source.exists():
            missing += 1
            continue
        path = Path(image["file_name"])
        group = path.parts[0] if len(path.parts) > 1 else path.stem
        split = group_splits[group]
        stem = f"{image_id:06d}_{source.stem}"
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, image_dir / f"{stem}{source.suffix.lower()}")
        lines = []
        for annotation in annotations[image_id]:
            label = "litter" if args.taxonomy == "binary" else group_name(categories[annotation["category_id"]])
            class_id = class_names.index(label)
            if args.task == "segment" and annotation.get("segmentation") and isinstance(annotation["segmentation"], list):
                polygons = [p for p in annotation["segmentation"] if len(p) >= 6]
                if polygons:
                    polygon = max(polygons, key=len)
                    normalized = [value / (image["width"] if i % 2 == 0 else image["height"]) for i, value in enumerate(polygon)]
                    lines.append(" ".join([str(class_id)] + [f"{v:.6f}" for v in normalized]))
                    counts[label] += 1
                    continue
            box = normalize_box(annotation["bbox"], image["width"], image["height"])
            lines.append(" ".join([str(class_id)] + [f"{v:.6f}" for v in box]))
            counts[label] += 1
        (label_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    dataset_root = destination.resolve().as_posix()
    yaml = f"path: {dataset_root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n" + "\n".join(f"  {i}: {name}" for i, name in enumerate(class_names)) + "\n"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "dataset.yaml").write_text(yaml, encoding="utf-8")
    report = {"converted_instances": dict(counts), "missing_images": missing, "task": args.task, "taxonomy": args.taxonomy}
    (destination / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (destination / "split_manifest.json").write_text(json.dumps(group_splits, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", choices=["detect", "segment"], default="segment")
    parser.add_argument("--taxonomy", choices=["action", "binary"], default="action")
    args = parser.parse_args()
    print(json.dumps(convert(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
