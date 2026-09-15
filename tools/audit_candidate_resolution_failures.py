from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from sanitation_vision.detectors import decode_drobotics_yolo11
from sanitation_vision.evaluation import bbox_iou
from tools.compare_candidate_runtime_profiles import validate_profile
from tools.run_s100p_onnx import preprocess
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import IMAGE_SUFFIXES, sha256, yolo_truth


TRUTH_COLOR = (255, 196, 0)
MATCH_COLOR = (20, 210, 80)
FALSE_POSITIVE_COLOR = (245, 55, 55)
MISS_COLOR = (40, 120, 255)


def match_frame(
    truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Match one frame using the same class-aware, score-ordered rule as evaluation."""
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    truth_status = [{**row, "matched": False} for row in truth]
    prediction_status: list[dict[str, Any]] = []
    for label in EXPECTED_CLASSES:
        truth_indices = [index for index, row in enumerate(truth_status) if row["label"] == label]
        unmatched = set(truth_indices)
        label_predictions = sorted(
            (row for row in predictions if row["label"] == label),
            key=lambda row: float(row.get("score", 0.0)),
            reverse=True,
        )
        for prediction in label_predictions:
            candidates = [
                (bbox_iou(prediction["bbox_xyxy"], truth_status[index]["bbox_xyxy"]), index)
                for index in unmatched
            ]
            best_iou, best_index = max(candidates, default=(0.0, -1))
            matched = best_index >= 0 and best_iou >= iou_threshold
            if matched:
                unmatched.remove(best_index)
                truth_status[best_index]["matched"] = True
            prediction_status.append(
                {
                    **prediction,
                    "matched": matched,
                    "matched_iou": float(best_iou),
                    "matched_truth_index": int(best_index) if matched else None,
                }
            )
    unknown_labels = sorted({str(row.get("label")) for row in predictions} - set(EXPECTED_CLASSES))
    if unknown_labels:
        raise ValueError(f"prediction contains unknown classes: {unknown_labels}")
    counts_by_class: dict[str, dict[str, int]] = {}
    for label in EXPECTED_CLASSES:
        label_truth = [row for row in truth_status if row["label"] == label]
        label_predictions = [row for row in prediction_status if row["label"] == label]
        tp = sum(bool(row["matched"]) for row in label_predictions)
        counts_by_class[label] = {
            "tp": tp,
            "fp": len(label_predictions) - tp,
            "fn": sum(not bool(row["matched"]) for row in label_truth),
        }
    counts = {
        key: sum(row[key] for row in counts_by_class.values())
        for key in ("tp", "fp", "fn")
    }
    return {
        "truth": truth_status,
        "predictions": prediction_status,
        "counts": counts,
        "counts_by_class": counts_by_class,
    }


def metrics(counts: dict[str, int]) -> dict[str, float | int]:
    tp, fp, fn = (int(counts[key]) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def aggregate_frame_counts(rows: list[dict[str, Any]], key: str) -> dict[str, float | int]:
    counts = {
        name: sum(int(row[key]["counts"][name]) for row in rows)
        for name in ("tp", "fp", "fn")
    }
    return metrics(counts)


def rank_review_frames(rows: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum <= 0:
        raise ValueError("maximum must be a positive integer")

    def priority(row: dict[str, Any]) -> tuple[int, int, int, str]:
        delta = row["candidate_960_minus_baseline_640"]
        changed = abs(int(delta["tp"])) + abs(int(delta["fp"])) + abs(int(delta["fn"]))
        errors = sum(
            int(row[model]["counts"][field])
            for model in ("baseline_640", "candidate_960")
            for field in ("fp", "fn")
        )
        small_truth = int(row["truth_strata_640"].get("tiny_le_6px", 0)) + int(
            row["truth_strata_640"].get("small_6_to_12px", 0)
        )
        return (-changed, -errors, -small_truth, str(row["image_id"]))

    return sorted(rows, key=priority)[:maximum]


def failure_tags(row: dict[str, Any]) -> list[str]:
    delta = row["candidate_960_minus_baseline_640"]
    tags = []
    if int(delta["fp"]) < 0:
        tags.append("960_fp_reduction")
    if int(delta["fp"]) > 0:
        tags.append("960_fp_increase")
    if int(delta["tp"]) > 0:
        tags.append("960_tp_gain")
    if int(delta["tp"]) < 0:
        tags.append("960_tp_loss")
    if int(row["candidate_960"]["counts"]["fn"]) > 0:
        tags.append("960_remaining_miss")
    if int(row["candidate_960"]["counts"]["fp"]) > 0:
        tags.append("960_remaining_false_positive")
    return tags or ["no_count_change"]


def input_box_strata(
    frame_truth: list[dict[str, Any]], image_size: tuple[int, int], input_size: int
) -> dict[str, int]:
    width, height = image_size
    scale = min(input_size / width, input_size / height)
    counts: Counter[str] = Counter()
    for row in frame_truth:
        x1, y1, x2, y2 = (float(value) for value in row["bbox_xyxy"])
        maximum_side = max(x2 - x1, y2 - y1) * scale
        if maximum_side <= 6.0:
            counts["tiny_le_6px"] += 1
        elif maximum_side <= 12.0:
            counts["small_6_to_12px"] += 1
        else:
            counts["regular_gt_12px"] += 1
    return {
        name: int(counts[name])
        for name in ("tiny_le_6px", "small_6_to_12px", "regular_gt_12px")
    }


def stratum_name(box: list[float] | tuple[float, ...], image_size: tuple[int, int]) -> str:
    width, height = image_size
    scale = min(640 / width, 640 / height)
    x1, y1, x2, y2 = (float(value) for value in box)
    maximum_side = max(x2 - x1, y2 - y1) * scale
    if maximum_side <= 6.0:
        return "tiny_le_6px"
    if maximum_side <= 12.0:
        return "small_6_to_12px"
    return "regular_gt_12px"


def recall_by_640_input_stratum(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    names = ("tiny_le_6px", "small_6_to_12px", "regular_gt_12px")
    counts = {
        name: {"truth": 0, "baseline_640_tp": 0, "candidate_960_tp": 0}
        for name in names
    }
    for row in rows:
        image_size = tuple(int(value) for value in row["image_size"])
        baseline_truth = row["baseline_640"]["truth"]
        candidate_truth = row["candidate_960"]["truth"]
        if len(baseline_truth) != len(candidate_truth):
            raise ValueError("paired models do not contain the same truth sequence")
        for baseline, candidate in zip(baseline_truth, candidate_truth, strict=True):
            if (
                baseline["label"] != candidate["label"]
                or list(baseline["bbox_xyxy"]) != list(candidate["bbox_xyxy"])
            ):
                raise ValueError("paired models do not reference identical ground truth")
            name = stratum_name(baseline["bbox_xyxy"], image_size)  # type: ignore[arg-type]
            counts[name]["truth"] += 1
            counts[name]["baseline_640_tp"] += int(bool(baseline["matched"]))
            counts[name]["candidate_960_tp"] += int(bool(candidate["matched"]))
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        truth_count = counts[name]["truth"]
        baseline_tp = counts[name]["baseline_640_tp"]
        candidate_tp = counts[name]["candidate_960_tp"]
        result[name] = {
            "truth": truth_count,
            "baseline_640": {
                "tp": baseline_tp,
                "fn": truth_count - baseline_tp,
                "recall": baseline_tp / truth_count if truth_count else None,
            },
            "candidate_960": {
                "tp": candidate_tp,
                "fn": truth_count - candidate_tp,
                "recall": candidate_tp / truth_count if truth_count else None,
            },
            "candidate_960_minus_baseline_640_tp": candidate_tp - baseline_tp,
            "candidate_960_minus_baseline_640_recall": (
                (candidate_tp - baseline_tp) / truth_count if truth_count else None
            ),
        }
    return result


def _draw_box(
    draw: ImageDraw.ImageDraw,
    box: list[float] | tuple[float, ...],
    color: tuple[int, int, int],
    label: str,
    width: int,
) -> None:
    x1, y1, x2, y2 = (float(value) for value in box)
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    draw.text((x1, max(0.0, y1 - 12.0)), label, fill=color, font=ImageFont.load_default())


def render_column(
    source: Image.Image,
    *,
    title: str,
    result: dict[str, Any] | None,
    truth: list[dict[str, Any]],
) -> Image.Image:
    rendered = source.copy()
    draw = ImageDraw.Draw(rendered)
    line_width = max(2, source.width // 640)
    if result is None:
        for row in truth:
            _draw_box(draw, row["bbox_xyxy"], TRUTH_COLOR, f"GT {row['label']}", line_width)
    else:
        for row in result["truth"]:
            if not bool(row["matched"]):
                _draw_box(draw, row["bbox_xyxy"], MISS_COLOR, f"MISS {row['label']}", line_width)
        for row in result["predictions"]:
            color = MATCH_COLOR if bool(row["matched"]) else FALSE_POSITIVE_COLOR
            prefix = "TP" if bool(row["matched"]) else "FP"
            _draw_box(
                draw,
                row["bbox_xyxy"],
                color,
                f"{prefix} {row['label']} {float(row['score']):.2f}",
                line_width,
            )
    tile = Image.new("RGB", (480, 300), "white")
    thumbnail = ImageOps.contain(rendered, (470, 270), Image.Resampling.LANCZOS)
    tile.paste(thumbnail, ((480 - thumbnail.width) // 2, 28))
    ImageDraw.Draw(tile).text((5, 7), title, fill="black", font=ImageFont.load_default())
    return tile


def render_review_panel(
    image_path: Path,
    row: dict[str, Any],
    output_path: Path,
) -> Image.Image:
    with Image.open(image_path) as opened:
        source = opened.convert("RGB")
    columns = [
        render_column(source, title="Ground truth (yellow)", result=None, truth=row["truth"]),
        render_column(
            source,
            title=f"640 TP/FP/FN {row['baseline_640']['counts']}",
            result=row["baseline_640"],
            truth=row["truth"],
        ),
        render_column(
            source,
            title=f"960 TP/FP/FN {row['candidate_960']['counts']}",
            result=row["candidate_960"],
            truth=row["truth"],
        ),
    ]
    panel = Image.new("RGB", (1440, 334), (235, 235, 235))
    for index, column in enumerate(columns):
        panel.paste(column, (index * 480, 34))
    caption = f"{row['image_id']} | {', '.join(row['failure_tags'])}"
    ImageDraw.Draw(panel).text((6, 8), caption, fill="black", font=ImageFont.load_default())
    panel.save(output_path, quality=92)
    return panel


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a paired 640/960 validation-only failure audit using frozen D-Robotics "
            "runtime thresholds; the public test is never opened"
        )
    )
    parser.add_argument("--baseline-profile", required=True, type=Path)
    parser.add_argument("--candidate-profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--review-images", type=int, default=12)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite paired failure audit: {output}")
    baseline_bundle = validate_profile(args.baseline_profile.resolve())
    candidate_bundle = validate_profile(args.candidate_profile.resolve())
    baseline_profile = baseline_bundle["profile"]
    candidate_profile = candidate_bundle["profile"]
    baseline_artifacts = baseline_profile["artifacts"]
    candidate_artifacts = candidate_profile["artifacts"]
    if (
        baseline_artifacts["dataset"]["sha256"] != candidate_artifacts["dataset"]["sha256"]
        or baseline_artifacts["dataset_report"]["sha256"]
        != candidate_artifacts["dataset_report"]["sha256"]
        or baseline_profile.get("preprocess") != candidate_profile.get("preprocess")
        or baseline_profile["postprocess"]["decoder"]
        != candidate_profile["postprocess"]["decoder"]
    ):
        raise ValueError("candidate profiles do not share the dataset and runtime contract")

    dataset = Path(baseline_artifacts["dataset"]["path"]).resolve()
    root = dataset.parent
    images = sorted(
        path
        for path in (root / "images" / "val").iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
    )
    baseline_threshold_report = baseline_bundle["threshold_report"]
    candidate_threshold_report = candidate_bundle["threshold_report"]
    expected_images = int(baseline_threshold_report["validation_images"])
    if len(images) != expected_images or int(candidate_threshold_report["validation_images"]) != expected_images:
        raise ValueError("validation image count differs from frozen runtime threshold evidence")
    truth = yolo_truth(images, root / "labels" / "val")
    truth_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in truth:
        truth_by_image[str(row["image_id"])].append(row)

    import onnxruntime as ort

    bundles = {
        "baseline_640": (baseline_bundle, baseline_profile),
        "candidate_960": (candidate_bundle, candidate_profile),
    }
    runtimes: dict[str, dict[str, Any]] = {}
    for key, (bundle, profile) in bundles.items():
        onnx_path = Path(profile["artifacts"]["onnx"]["path"]).resolve()
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inputs = list(session.get_inputs())
        if len(inputs) != 1 or list(inputs[0].shape) != profile["input_shape_nchw"]:
            raise ValueError(f"{key} ONNX input differs from its profile manifest")
        runtimes[key] = {
            "session": session,
            "input": inputs[0],
            "shape": tuple(int(value) for value in inputs[0].shape),
            "thresholds": {
                label: float(bundle["threshold_report"]["classes"][label]["threshold"])
                for label in EXPECTED_CLASSES
            },
            "floor": float(bundle["threshold_report"]["inference_floor"]),
            "nms_iou": float(bundle["threshold_report"]["nms_iou"]),
        }

    rows: list[dict[str, Any]] = []
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        frame_truth = truth_by_image[image_path.name]
        frame_results: dict[str, Any] = {}
        for key, runtime in runtimes.items():
            shape = runtime["shape"]
            tensor = preprocess(image, width=shape[3], height=shape[2])
            outputs = runtime["session"].run(None, {runtime["input"].name: tensor})
            decoded = decode_drobotics_yolo11(
                outputs,
                image_width=image.width,
                image_height=image.height,
                class_names=EXPECTED_CLASSES,
                confidence=runtime["floor"],
                nms_iou=runtime["nms_iou"],
                input_width=shape[3],
                input_height=shape[2],
            )
            predictions = [
                detection.to_dict()
                for detection in decoded
                if float(detection.score) >= runtime["thresholds"][detection.label]
            ]
            frame_results[key] = match_frame(frame_truth, predictions)
        base_counts = frame_results["baseline_640"]["counts"]
        candidate_counts = frame_results["candidate_960"]["counts"]
        row = {
            "image_id": image_path.name,
            "image_sha256": sha256(image_path),
            "image_size": [image.width, image.height],
            "truth": frame_truth,
            "truth_strata_640": input_box_strata(frame_truth, image.size, 640),
            "truth_strata_960": input_box_strata(frame_truth, image.size, 960),
            **frame_results,
            "candidate_960_minus_baseline_640": {
                name: int(candidate_counts[name]) - int(base_counts[name])
                for name in ("tp", "fp", "fn")
            },
        }
        row["failure_tags"] = failure_tags(row)
        rows.append(row)
        print(f"paired validation inference {index}/{len(images)}: {image_path.name}")

    observed = {
        key: aggregate_frame_counts(rows, key)
        for key in ("baseline_640", "candidate_960")
    }
    expected = {
        "baseline_640": baseline_threshold_report["micro"],
        "candidate_960": candidate_threshold_report["micro"],
    }
    for key in observed:
        if any(int(observed[key][name]) != int(expected[key][name]) for name in ("tp", "fp", "fn")):
            raise ValueError(f"{key} paired audit does not reproduce frozen threshold counts")

    output.mkdir(parents=True)
    review_dir = output / "review"
    review_dir.mkdir()
    selected = rank_review_frames(rows, args.review_images)
    panels: list[Image.Image] = []
    selected_records = []
    image_lookup = {path.name: path for path in images}
    for index, row in enumerate(selected):
        panel_path = review_dir / f"{index:02d}_{Path(row['image_id']).stem}.jpg"
        panel = render_review_panel(image_lookup[row["image_id"]], row, panel_path)
        panels.append(panel)
        selected_records.append(
            {
                "rank": index,
                "image_id": row["image_id"],
                "failure_tags": row["failure_tags"],
                "panel": _artifact(panel_path),
            }
        )
    contact_sheet = Image.new("RGB", (1440, 334 * len(panels)), (225, 225, 225))
    for index, panel in enumerate(panels):
        contact_sheet.paste(panel, (0, index * 334))
    contact_sheet_path = review_dir / "contact_sheet.jpg"
    contact_sheet.save(contact_sheet_path, quality=92)

    tag_counts = Counter(tag for row in rows for tag in row["failure_tags"])
    report = {
        "schema": "sanitation-candidate-resolution-failure-audit/1",
        "split": "val",
        "public_test_evaluated": False,
        "matching": "score-ordered same-class box IoU >= 0.50",
        "profiles": {
            "baseline_640": _artifact(args.baseline_profile.resolve()),
            "candidate_960": _artifact(args.candidate_profile.resolve()),
        },
        "dataset": _artifact(dataset),
        "dataset_report": _artifact(Path(baseline_artifacts["dataset_report"]["path"])),
        "validation_images": len(images),
        "observed_micro": observed,
        "frozen_micro_reproduced": True,
        "recall_by_640_input_truth_stratum": recall_by_640_input_stratum(rows),
        "failure_tag_frame_counts": dict(sorted(tag_counts.items())),
        "review_selection": {
            "rule": "largest absolute TP/FP/FN count change, then combined errors, then 640 tiny/small truths, then image_id",
            "maximum": args.review_images,
            "records": selected_records,
            "contact_sheet": _artifact(contact_sheet_path),
        },
        "per_image": rows,
        "qualification": {
            "real_public_validation_diagnostic": True,
            "public_test_evaluated": False,
            "openexplore_int8_hbm": "not_run",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "authorized_for_autonomous_cleaning": False,
            "motion_authorized": False,
        },
        "scope": (
            "This audit explains validation-only differences between two floating ONNX runtime "
            "profiles. It may guide train/validation error analysis but is not target-vehicle, HBM, "
            "mapping-safety or motion evidence."
        ),
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": _artifact(report_path),
                "observed_micro": observed,
                "recall_by_640_input_truth_stratum": report["recall_by_640_input_truth_stratum"],
                "failure_tag_frame_counts": report["failure_tag_frame_counts"],
                "contact_sheet": report["review_selection"]["contact_sheet"],
                "qualification": report["qualification"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
