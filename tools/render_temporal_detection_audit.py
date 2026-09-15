from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sanitation_vision.evaluation import bbox_iou
from tools.evaluate_temporal_detection import sha256_file
from tools.select_detection_threshold import IMAGE_SUFFIXES, read_ground_truth


def focus_box(
    boxes: list[list[float]], image_size: tuple[int, int], target_aspect: float = 3.0,
) -> tuple[int, int, int, int]:
    width, height = image_size
    if not boxes:
        return 0, 0, width, height
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    crop_width = max(160.0, (right - left) * 7.0)
    crop_height = max(80.0, (bottom - top) * 7.0)
    if crop_width / crop_height < target_aspect:
        crop_width = crop_height * target_aspect
    else:
        crop_height = crop_width / target_aspect
    crop_width = min(float(width), crop_width)
    crop_height = min(float(height), crop_height)
    x1 = max(0.0, min(float(width) - crop_width, center_x - crop_width / 2.0))
    y1 = max(0.0, min(float(height) - crop_height, center_y - crop_height / 2.0))
    return (
        int(math.floor(x1)),
        int(math.floor(y1)),
        int(math.ceil(x1 + crop_width)),
        int(math.ceil(y1 + crop_height)),
    )


def select_worst_run_frames(report: dict, frame_records: list[dict], runs: int) -> list[list[dict]]:
    selected: list[list[dict]] = []
    for run in report["temporal"]["worst_positive_runs"][:runs]:
        matching = sorted(
            (
                item for item in frame_records
                if item["sequence_id"] == run["sequence_id"]
                and int(run["start_frame"]) <= int(item["frame_number"]) <= int(run["end_frame"])
            ),
            key=lambda item: int(item["frame_number"]),
        )
        if not matching:
            raise ValueError(f"no per-frame records found for run {run}")
        selected.append(matching)
    return selected


def _draw_boxes(
    canvas: Image.Image,
    boxes: list[tuple[list[float], tuple[int, int, int], str]],
    source_box: tuple[int, int, int, int],
    destination_box: tuple[int, int, int, int],
) -> None:
    draw = ImageDraw.Draw(canvas)
    sx1, sy1, sx2, sy2 = source_box
    dx1, dy1, dx2, dy2 = destination_box
    scale_x = (dx2 - dx1) / max(1.0, sx2 - sx1)
    scale_y = (dy2 - dy1) / max(1.0, sy2 - sy1)
    for box, color, text in boxes:
        x1 = dx1 + (box[0] - sx1) * scale_x
        y1 = dy1 + (box[1] - sy1) * scale_y
        x2 = dx1 + (box[2] - sx1) * scale_x
        y2 = dy1 + (box[3] - sy1) * scale_y
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        if text:
            draw.text((x1 + 2, max(dy1, y1 - 11)), text, fill=color, font=ImageFont.load_default())


def _prediction_is_true_positive(prediction: dict, truths: list[dict], iou_threshold: float) -> bool:
    return any(
        prediction["label"] == truth["label"]
        and bbox_iou(prediction["bbox_xyxy"], truth["bbox_xyxy"]) >= iou_threshold
        for truth in truths
    )


def render_contact_sheet(
    run_frames: list[dict], image_paths: dict[str, Path], truth_by_image: dict[str, list[dict]],
    output: Path, iou_threshold: float, columns: int = 5,
) -> list[dict]:
    tile_width, full_height, crop_height, caption_height = 420, 236, 140, 44
    tile_height = full_height + crop_height + caption_height
    rows = math.ceil(len(run_frames) / columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), (28, 28, 28))
    manifest: list[dict] = []
    for index, record in enumerate(run_frames):
        image_id = str(record["image_id"])
        image_path = image_paths[image_id]
        with Image.open(image_path) as opened:
            source = opened.convert("RGB")
        width, height = source.size
        truths = truth_by_image[image_id]
        predictions = list(record.get("predictions", []))
        box_descriptors: list[tuple[list[float], tuple[int, int, int], str]] = [
            (list(item["bbox_xyxy"]), (70, 255, 90), "GT") for item in truths
        ]
        for item in predictions:
            matched = _prediction_is_true_positive(item, truths, iou_threshold)
            color = (40, 190, 255) if matched else (255, 70, 70)
            box_descriptors.append((
                list(item["bbox_xyxy"]), color, f"P {float(item['score']):.2f}",
            ))

        col = index % columns
        row = index // columns
        offset_x, offset_y = col * tile_width, row * tile_height
        full = source.resize((tile_width, full_height), Image.Resampling.LANCZOS)
        sheet.paste(full, (offset_x, offset_y))
        _draw_boxes(
            sheet, box_descriptors, (0, 0, width, height),
            (offset_x, offset_y, offset_x + tile_width, offset_y + full_height),
        )

        truth_boxes = [list(item["bbox_xyxy"]) for item in truths]
        crop_box = focus_box(truth_boxes, (width, height))
        crop = source.crop(crop_box).resize((tile_width, crop_height), Image.Resampling.LANCZOS)
        crop_y = offset_y + full_height
        sheet.paste(crop, (offset_x, crop_y))
        _draw_boxes(
            sheet, box_descriptors, crop_box,
            (offset_x, crop_y, offset_x + tile_width, crop_y + crop_height),
        )

        draw = ImageDraw.Draw(sheet)
        caption_y = offset_y + full_height + crop_height
        draw.text(
            (offset_x + 5, caption_y + 4),
            f"frame {record['frame_number']}  TP/FP/FN={record['tp']}/{record['fp']}/{record['fn']}",
            fill=(245, 245, 245), font=ImageFont.load_default(),
        )
        draw.text(
            (offset_x + 5, caption_y + 21),
            "green=GT  cyan=matched prediction  red=unmatched prediction",
            fill=(210, 210, 210), font=ImageFont.load_default(),
        )
        manifest.append({
            "image_id": image_id,
            "image_path": str(image_path),
            "image_sha256": sha256_file(image_path),
            "frame_number": int(record["frame_number"]),
            "tp": int(record["tp"]),
            "fp": int(record["fp"]),
            "fn": int(record["fn"]),
            "focus_box_xyxy": list(crop_box),
            "ground_truth_boxes_xyxy": truth_boxes,
            "ground_truth_sizes_px": [
                {
                    "width": float(box[2] - box[0]),
                    "height": float(box[3] - box[1]),
                    "maximum_dimension": float(max(box[2] - box[0], box[3] - box[1])),
                }
                for box in truth_boxes
            ],
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92, subsampling=0)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render full-frame and target-zoom panels for the worst temporal detection run."
    )
    parser.add_argument("--report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1 or args.columns < 1:
        raise ValueError("runs and columns must be positive")

    report_path = Path(args.report).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "sanitation-temporal-detection-diagnostic/1":
        raise ValueError("unsupported temporal report schema")
    records_path = Path(report["per_frame_predictions"]).resolve()
    if sha256_file(records_path) != report["per_frame_predictions_sha256"]:
        raise ValueError("per-frame prediction sidecar SHA-256 mismatch")
    frame_records = [
        json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    selected_runs = select_worst_run_frames(report, frame_records, args.runs)
    root = Path(report["dataset_root"]).resolve()
    images_dir = root / "images" / report["split"]
    labels_dir = root / "labels" / report["split"]
    images = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    image_paths = {path.stem: path for path in images}
    truth = read_ground_truth(images_dir, labels_dir)
    truth_by_image: dict[str, list[dict]] = defaultdict(list)
    for item in truth:
        truth_by_image[str(item["image_id"])].append(item)

    output = Path(args.output).resolve()
    visual_runs = []
    for index, run_frames in enumerate(selected_runs):
        run_output = output if len(selected_runs) == 1 else output.with_name(f"{output.stem}_run{index + 1}{output.suffix}")
        manifest = render_contact_sheet(
            run_frames, image_paths, truth_by_image, run_output,
            float(report["iou"]), columns=args.columns,
        )
        source_run = report["temporal"]["worst_positive_runs"][index]
        visual_runs.append({
            "rank": index + 1,
            "source_run": source_run,
            "contact_sheet": str(run_output),
            "contact_sheet_sha256": sha256_file(run_output),
            "ground_truth_size_summary_px": _size_summary(manifest),
            "frames": manifest,
        })
    visual_report = {
        "schema": "sanitation-temporal-detection-visual-audit/1",
        "source_report": str(report_path),
        "source_report_sha256": sha256_file(report_path),
        "legend": {
            "ground_truth": "green",
            "matched_prediction": "cyan",
            "unmatched_prediction": "red",
            "upper_panel": "full image",
            "lower_panel": "ground-truth-centered zoom",
        },
        "runs": visual_runs,
        "qualified_for_target_vehicle": False,
    }
    visual_report_path = output.with_name(f"{output.stem}_report.json")
    visual_report_path.write_text(json.dumps(visual_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "visual_report": str(visual_report_path),
        "visual_report_sha256": sha256_file(visual_report_path),
        "runs": [
            {
                "rank": item["rank"],
                "source_run": item["source_run"],
                "contact_sheet": item["contact_sheet"],
                "contact_sheet_sha256": item["contact_sheet_sha256"],
            }
            for item in visual_runs
        ],
    }, ensure_ascii=False, indent=2))


def _size_summary(manifest: list[dict]) -> dict:
    sizes = [
        size
        for frame in manifest
        for size in frame["ground_truth_sizes_px"]
    ]
    if not sizes:
        return {"instances": 0, "median_width": None, "median_height": None,
                "median_maximum_dimension": None, "minimum_maximum_dimension": None,
                "maximum_maximum_dimension": None}
    maximum_dimensions = [float(item["maximum_dimension"]) for item in sizes]
    return {
        "instances": len(sizes),
        "median_width": statistics.median(float(item["width"]) for item in sizes),
        "median_height": statistics.median(float(item["height"]) for item in sizes),
        "median_maximum_dimension": statistics.median(maximum_dimensions),
        "minimum_maximum_dimension": min(maximum_dimensions),
        "maximum_maximum_dimension": max(maximum_dimensions),
    }


if __name__ == "__main__":
    main()
