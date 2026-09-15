from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from tools.evaluate_lost_and_found_candidate import (
    _prediction_masks,
    _truth_mask,
    component_detection_counts,
    validate_conversion_report,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_review_rows(rows: list[dict], count: int) -> list[dict]:
    positives = sorted(
        (row for row in rows if row["truth_pixels"] > 0), key=lambda row: row["iou"]
    )
    if not positives:
        raise ValueError("validation review contains no hazard-positive frames")
    count = min(count, len(positives))
    indices = np.linspace(0, len(positives) - 1, count).round().astype(int)
    return [positives[int(index)] for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render quantile-spaced LostAndFound validation failure/success overlays."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--conversion-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--fixed-review-report",
        type=Path,
        help="Render the exact image rows from an earlier review instead of rescanning all validation images",
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not 0.0 < args.threshold <= 1.0 or args.count <= 0 or args.batch <= 0:
        raise SystemExit("threshold/count/batch must be positive and threshold no greater than 1")

    from ultralytics import YOLO

    conversion, records = validate_conversion_report(args.conversion_report.resolve(), "val")
    selection_description = "hazard-positive validation frames at evenly spaced IoU quantiles"
    if args.fixed_review_report is not None:
        fixed = json.loads(args.fixed_review_report.read_text(encoding="utf-8"))
        if fixed.get("schema") != "lost-and-found-visual-validation-review/1":
            raise ValueError("fixed review report has the wrong schema")
        requested = [str(Path(row["image"]).resolve()) for row in fixed["rows"]]
        available = {str(Path(record["image"]).resolve()): record for record in records}
        if len(requested) != len(set(requested)) or any(path not in available for path in requested):
            raise ValueError("fixed review rows are duplicate or absent from current validation")
        records = [available[path] for path in requested]
        selection_description = (
            "exact validation frames inherited from the fixed review report for paired visual comparison"
        )
    by_image = {str(Path(record["image"]).resolve()): record for record in records}
    results = YOLO(str(args.model.resolve())).predict(
        list(by_image),
        imgsz=args.image_size,
        conf=args.threshold,
        iou=0.6,
        max_det=1000,
        device=args.device,
        batch=args.batch,
        retina_masks=True,
        stream=True,
        verbose=False,
    )
    rows = []
    started = time.perf_counter()
    for result_index, result in enumerate(results, start=1):
        image_path = str(Path(result.path).resolve())
        record = by_image[image_path]
        truth = _truth_mask(record, conversion)
        prediction = np.zeros_like(truth)
        for confidence, mask in _prediction_masks(result, *truth.shape):
            if confidence >= args.threshold:
                prediction |= mask
        intersection = int(np.count_nonzero(truth & prediction))
        union = int(np.count_nonzero(truth | prediction))
        rows.append(
            {
                "record": record,
                "truth": truth,
                "prediction": prediction,
                "truth_pixels": int(np.count_nonzero(truth)),
                "predicted_pixels": int(np.count_nonzero(prediction)),
                "iou": intersection / union if union else 1.0,
            }
        )
        if result_index % 25 == 0 or result_index == len(records):
            print(json.dumps({
                "review_progress": result_index,
                "total": len(records),
                "elapsed_s": round(time.perf_counter() - started, 2),
            }), flush=True)
    if len(rows) != len(records):
        raise ValueError(f"model returned {len(rows)} results for {len(records)} records")

    selected = rows if args.fixed_review_report is not None else choose_review_rows(rows, args.count)
    args.output.mkdir(parents=True, exist_ok=False)
    cards = []
    report_rows = []
    for index, row in enumerate(selected):
        image_path = Path(row["record"]["image"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode converted image: {image_path}")
        truth = row["truth"]
        prediction = row["prediction"]
        counts = component_detection_counts(truth, prediction, 0.25)
        overlay = image.copy()
        overlay[truth] = (0, 190, 0)
        overlay[prediction] = (0, 0, 220)
        overlay[truth & prediction] = (0, 220, 220)
        blended = cv2.addWeighted(image, 0.55, overlay, 0.45, 0)
        caption = (
            f"q{index + 1:02d} IoU={row['iou']:.3f} "
            f"comp TP/FP/FN={counts['tp']}/{counts['fp']}/{counts['fn']}"
        )
        cv2.rectangle(blended, (0, 0), (blended.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(
            blended, caption, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
        output_image = args.output / f"review_{index + 1:02d}.jpg"
        cv2.imwrite(str(output_image), blended, [cv2.IMWRITE_JPEG_QUALITY, 94])
        cards.append(cv2.resize(blended, (512, 192), interpolation=cv2.INTER_AREA))
        report_rows.append(
            {
                "image": str(image_path.resolve()),
                "image_sha256": row["record"]["image_sha256"],
                "render": str(output_image.resolve()),
                "render_sha256": sha256_file(output_image),
                "iou": row["iou"],
                "truth_pixels": row["truth_pixels"],
                "predicted_pixels": row["predicted_pixels"],
                "component_iou_0_25": counts,
            }
        )
    columns = 3
    blank = np.zeros_like(cards[0])
    while len(cards) % columns:
        cards.append(blank.copy())
    panel = np.vstack(
        [np.hstack(cards[start : start + columns]) for start in range(0, len(cards), columns)]
    )
    panel_path = args.output / "validation_quantile_panel.jpg"
    cv2.imwrite(str(panel_path), panel, [cv2.IMWRITE_JPEG_QUALITY, 94])
    report = {
        "schema": "lost-and-found-visual-validation-review/1",
        "selection": selection_description,
        "fixed_review_report": (
            str(args.fixed_review_report.resolve()) if args.fixed_review_report is not None else None
        ),
        "legend": {"green": "truth only", "red": "prediction only", "yellow": "overlap"},
        "model": str(args.model.resolve()),
        "model_sha256": sha256_file(args.model),
        "conversion_report": str(args.conversion_report.resolve()),
        "conversion_report_sha256": sha256_file(args.conversion_report),
        "threshold": args.threshold,
        "validation_images_evaluated": len(rows),
        "prediction_batch_size": args.batch,
        "elapsed_s": time.perf_counter() - started,
        "panel": str(panel_path.resolve()),
        "panel_sha256": sha256_file(panel_path),
        "rows": report_rows,
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
