from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.detectors import UltralyticsDetector


GROUND_TRUTH_COLOR = (40, 210, 80)
PREDICTION_COLOR = (255, 70, 50)
TRASH_BIN_COLOR = (170, 70, 230)
CANDIDATE_CLASSES = {"Plastic", "Pile", "Face mask"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_polygon(draw: ImageDraw.ImageDraw, polygon: list[float], color: tuple[int, int, int], width: int) -> None:
    if len(polygon) < 6 or len(polygon) % 2:
        return
    points = list(zip(polygon[0::2], polygon[1::2]))
    draw.line([*points, points[0]], fill=color, width=width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render frozen pLitterStreet truth/prediction audit panels")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--threshold-report", required=True, type=Path)
    parser.add_argument("--subset-root", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--prediction-label", default="litter")
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite visual audit: {output}")
    output.mkdir(parents=True)
    model = args.model.resolve()
    threshold_path = args.threshold_report.resolve()
    threshold_report = json.loads(threshold_path.read_text(encoding="utf-8"))
    if threshold_report["model_sha256"] != file_sha256(model):
        raise ValueError("model hash does not match frozen threshold report")
    subset_report_path = args.subset_root.resolve() / "report.json"
    if threshold_report["dataset_report_sha256"] != file_sha256(subset_report_path):
        raise ValueError("subset manifest hash does not match frozen threshold report")
    confidence = float(threshold_report["selected_confidence"])

    dataset = json.loads(args.annotations.read_text(encoding="utf-8"))
    categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
    images = {int(item["id"]): item for item in dataset["images"]}
    image_by_name = {str(item["file_name"]): item for item in dataset["images"]}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in dataset["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    local_images = sorted(
        (args.subset_root.resolve() / "images" / args.split).glob("*.jpg"),
        key=lambda path: hashlib.sha256(path.name.encode("utf-8")).hexdigest(),
    )[:args.max_images]
    detector = UltralyticsDetector(
        str(model), confidence=confidence, iou=0.55, image_size=640,
    )
    panels = []
    records = []
    for index, image_path in enumerate(local_images):
        source = Image.open(image_path).convert("RGB")
        image_record = image_by_name[image_path.name]
        annotations = annotations_by_image[int(image_record["id"])]
        predictions = [
            item for item in detector.predict(str(image_path))
            if item.label == args.prediction_label
        ]
        truth_overlay = source.copy()
        truth_draw = ImageDraw.Draw(truth_overlay)
        line_width = max(2, source.width // 640)
        candidate_count = 0
        trash_count = 0
        for annotation in annotations:
            category = categories[int(annotation["category_id"])]
            color = GROUND_TRUTH_COLOR if category in CANDIDATE_CLASSES else TRASH_BIN_COLOR
            candidate_count += int(category in CANDIDATE_CLASSES)
            trash_count += int(category == "Trash bin")
            for polygon in annotation.get("segmentation") or []:
                draw_polygon(truth_draw, polygon, color, line_width)
            x, y, width, height = (float(value) for value in annotation["bbox"])
            truth_draw.rectangle((x, y, x + width, y + height), outline=color, width=line_width)
            truth_draw.text((x, max(0, y - 14)), category, fill=color, font=ImageFont.load_default())

        prediction_overlay = source.copy()
        prediction_draw = ImageDraw.Draw(prediction_overlay)
        for prediction in predictions:
            x1, y1, x2, y2 = prediction.bbox_xyxy
            prediction_draw.rectangle((x1, y1, x2, y2), outline=PREDICTION_COLOR, width=line_width)
            if prediction.polygon:
                flattened = [coordinate for point in prediction.polygon for coordinate in point]
                draw_polygon(prediction_draw, flattened, PREDICTION_COLOR, line_width)
            prediction_draw.text(
                (x1, max(0, y1 - 14)), f"pred {prediction.score:.2f}",
                fill=PREDICTION_COLOR, font=ImageFont.load_default(),
            )

        panel = Image.new("RGB", (960, 300), "white")
        for column, overlay in enumerate((truth_overlay, prediction_overlay)):
            thumbnail = ImageOps.contain(overlay, (470, 260), Image.Resampling.LANCZOS)
            panel.paste(thumbnail, (column * 480 + (470 - thumbnail.width) // 2, 35))
        header = (
            f"{index:02d} {image_path.name} | GT green, bin purple: {candidate_count}/{trash_count} | "
            f"pred red: {len(predictions)}"
        )
        ImageDraw.Draw(panel).text((5, 7), header, fill="black", font=ImageFont.load_default())
        panel_path = output / f"{index:02d}_{image_path.stem}_audit.jpg"
        panel.save(panel_path, quality=95)
        panels.append(panel)
        records.append({
            "file_name": image_path.name,
            "image_id": int(image_record["id"]),
            "capture_group": image_record["capture_group"],
            "candidate_ground_truth": candidate_count,
            "trash_bin_ground_truth": trash_count,
            "litter_predictions": len(predictions),
            "panel": panel_path.name,
        })

    sheet = Image.new("RGB", (960, 300 * len(panels)), (230, 230, 230))
    for index, panel in enumerate(panels):
        sheet.paste(panel, (0, index * 300))
    sheet_path = output / "contact_sheet.jpg"
    sheet.save(sheet_path, quality=95)
    report = {
        "schema": "plitterstreet-model-visual-audit/1",
        "model": str(model),
        "model_sha256": file_sha256(model),
        "threshold_report": str(threshold_path),
        "threshold_report_sha256": file_sha256(threshold_path),
        "confidence": confidence,
        "split": args.split,
        "selection": "label-agnostic SHA-256 ordering of local file names",
        "legend": {
            "green": "candidate litter ground truth",
            "purple": "Trash bin ground truth, obstacle not litter",
            "red": "frozen-threshold litter prediction",
        },
        "records": records,
        "contact_sheet": sheet_path.name,
        "scope_warning": "Qualitative public-domain audit only; panels are not used for tuning.",
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
