from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw, ImageFont

from tools.audit_roadwork_annotations import (
    DYNAMIC_OBSTACLE_CLASSES,
    GPS_TRAIN_MEMBER,
    GPS_VAL_MEMBER,
    IGNORED_CLASSES,
    STATIC_OBSTACLE_CLASSES,
)


ROLE_COLORS = {
    "static_obstacle": (255, 88, 40, 105),
    "dynamic_obstacle": (40, 180, 255, 105),
    "ignored": (180, 180, 180, 85),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def role_for(name: str) -> str:
    if name in STATIC_OBSTACLE_CLASSES:
        return "static_obstacle"
    if name in DYNAMIC_OBSTACLE_CLASSES:
        return "dynamic_obstacle"
    if name in IGNORED_CLASSES:
        return "ignored"
    raise ValueError(f"unreviewed ROADWork class: {name}")


def render_image(image_path: Path, annotations: list[dict], categories: dict[int, str], output: Path) -> dict:
    with Image.open(image_path) as source:
        source.load()
        base = source.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    counts: dict[str, int] = {}
    roles: dict[str, int] = {name: 0 for name in ROLE_COLORS}
    for annotation in annotations:
        name = categories[int(annotation["category_id"])]
        role = role_for(name)
        counts[name] = counts.get(name, 0) + 1
        roles[role] += 1
        color = ROLE_COLORS[role]
        for polygon in annotation.get("segmentation", []):
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                continue
            points = [(float(polygon[i]), float(polygon[i + 1])) for i in range(0, len(polygon), 2)]
            draw.polygon(points, fill=color, outline=color[:3] + (255,), width=3)
    composed = Image.alpha_composite(base, overlay)
    legend_height = 84
    canvas = Image.new("RGB", (composed.width, composed.height + legend_height), "white")
    canvas.paste(composed.convert("RGB"), (0, 0))
    legend = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    x = 16
    for role, color in ROLE_COLORS.items():
        legend.rectangle((x, composed.height + 12, x + 24, composed.height + 36), fill=color[:3])
        legend.text((x + 32, composed.height + 16), f"{role}: {roles[role]}", fill="black", font=font)
        x += 260
    classes_text = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    legend.text((16, composed.height + 50), classes_text, fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return {
        "source_image": str(image_path.resolve()),
        "source_sha256": sha256_file(image_path),
        "decoded_size": list(base.size),
        "output": str(output.resolve()),
        "output_sha256": sha256_file(output),
        "annotation_count": len(annotations),
        "class_counts": dict(sorted(counts.items())),
        "role_counts": roles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render deterministic ROADWork role-mapping audit overlays")
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--filename", action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    datasets = []
    with zipfile.ZipFile(args.annotations) as archive:
        for member in (GPS_TRAIN_MEMBER, GPS_VAL_MEMBER):
            with archive.open(member) as stream:
                datasets.append(json.load(stream))
    image_records = {}
    annotations_by_image: dict[str, list[dict]] = {}
    categories: dict[int, str] = {}
    for dataset in datasets:
        categories.update({int(item["id"]): str(item["name"]) for item in dataset["categories"]})
        id_to_name = {int(item["id"]): str(item["file_name"]) for item in dataset["images"]}
        image_records.update({str(item["file_name"]): item for item in dataset["images"]})
        for annotation in dataset["annotations"]:
            filename = id_to_name[int(annotation["image_id"])]
            annotations_by_image.setdefault(filename, []).append(annotation)

    records = []
    for filename in args.filename:
        if filename not in image_records:
            raise SystemExit(f"annotated filename not found: {filename}")
        image_path = args.images / filename
        if not image_path.is_file():
            raise SystemExit(f"image file not found: {image_path}")
        output = args.output / f"{Path(filename).stem}_roles.png"
        records.append(render_image(image_path, annotations_by_image[filename], categories, output))

    reviewed_classes = sorted({name for record in records for name in record["class_counts"]})
    report = {
        "schema": "roadwork-visual-role-audit/1",
        "annotation_archive_sha256": sha256_file(args.annotations),
        "selection_method": "greedy set cover over non-ignored GPS-validation classes, tie-broken deterministically",
        "records": records,
        "reviewed_classes": reviewed_classes,
        "all_mapped_classes_present": set(reviewed_classes) == (
            STATIC_OBSTACLE_CLASSES | DYNAMIC_OBSTACLE_CLASSES
        ),
        "human_review": {
            "complete": False,
            "note": "Overlays are generated evidence. A named human reviewer must inspect them before this field can become true.",
        },
        "training_source_qualified": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
