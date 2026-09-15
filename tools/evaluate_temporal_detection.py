from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.evaluation import bbox_iou
from tools.select_detection_threshold import IMAGE_SUFFIXES, read_ground_truth


FRAME_PATTERN = re.compile(r"^(?P<sequence>.+)_frame(?P<frame>[0-9]+)$", re.IGNORECASE)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_frame_identity(image_id: str) -> tuple[str, int]:
    match = FRAME_PATTERN.fullmatch(image_id)
    if match is None:
        raise ValueError(
            f"image stem does not end in _frame<integer>: {image_id!r}; "
            "sequence continuity would be ambiguous"
        )
    return match.group("sequence"), int(match.group("frame"))


def match_frame(
    ground_truth: list[dict], predictions: list[dict], iou_threshold: float,
) -> dict[str, int | bool]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    matched_truth: set[int] = set()
    tp = 0
    fp = 0
    ordered_predictions = sorted(
        predictions, key=lambda item: float(item.get("score", 0.0)), reverse=True,
    )
    for prediction in ordered_predictions:
        candidates = [
            (bbox_iou(prediction["bbox_xyxy"], truth["bbox_xyxy"]), index)
            for index, truth in enumerate(ground_truth)
            if index not in matched_truth and prediction["label"] == truth["label"]
        ]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        if best_iou >= iou_threshold:
            matched_truth.add(best_index)
            tp += 1
        else:
            fp += 1
    fn = len(ground_truth) - len(matched_truth)
    return {
        "ground_truth_count": len(ground_truth),
        "prediction_count": len(predictions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ground_truth_positive": bool(ground_truth),
        "has_true_positive": tp > 0,
        "has_false_positive": fp > 0,
    }


def _longest_false_streak(values: Iterable[bool]) -> int:
    longest = 0
    current = 0
    for value in values:
        if value:
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def _has_confirmation(frames: list[dict], window_frames: int) -> bool:
    detected_numbers = [
        int(item["frame_number"]) for item in frames if bool(item["has_true_positive"])
    ]
    return any(
        later - earlier <= window_frames
        for index, earlier in enumerate(detected_numbers)
        for later in detected_numbers[index + 1 :]
    )


def analyze_temporal_frames(
    frames: list[dict], *, max_frame_gap: int = 1, confirmation_window_frames: int = 3,
) -> dict:
    if max_frame_gap < 1:
        raise ValueError("max_frame_gap must be at least 1")
    if confirmation_window_frames < 1:
        raise ValueError("confirmation_window_frames must be at least 1")
    if not frames:
        raise ValueError("at least one frame is required")

    by_sequence: dict[str, list[dict]] = defaultdict(list)
    seen_identity: set[tuple[str, int]] = set()
    for item in frames:
        identity = (str(item["sequence_id"]), int(item["frame_number"]))
        if identity in seen_identity:
            raise ValueError(f"duplicate sequence/frame identity: {identity}")
        seen_identity.add(identity)
        by_sequence[identity[0]].append(item)

    runs: list[dict] = []
    clips = 0
    per_sequence: list[dict] = []
    for sequence_id, sequence_frames in sorted(by_sequence.items()):
        ordered = sorted(sequence_frames, key=lambda item: int(item["frame_number"]))
        sequence_runs: list[dict] = []
        current_run: list[dict] = []
        previous_number: int | None = None
        sequence_clips = 0
        for item in ordered:
            number = int(item["frame_number"])
            new_clip = previous_number is None or number - previous_number > max_frame_gap
            if new_clip:
                sequence_clips += 1
                if current_run:
                    sequence_runs.append(_summarize_positive_run(current_run, confirmation_window_frames))
                    current_run = []
            if not bool(item["ground_truth_positive"]):
                if current_run:
                    sequence_runs.append(_summarize_positive_run(current_run, confirmation_window_frames))
                    current_run = []
            else:
                current_run.append(item)
            previous_number = number
        if current_run:
            sequence_runs.append(_summarize_positive_run(current_run, confirmation_window_frames))
        clips += sequence_clips
        runs.extend(sequence_runs)
        positive = [item for item in ordered if bool(item["ground_truth_positive"])]
        empty = [item for item in ordered if not bool(item["ground_truth_positive"])]
        per_sequence.append({
            "sequence_id": sequence_id,
            "frames": len(ordered),
            "clips": sequence_clips,
            "positive_frames": len(positive),
            "positive_frames_with_true_positive": sum(bool(item["has_true_positive"]) for item in positive),
            "empty_frames": len(empty),
            "empty_frames_with_false_positive": sum(bool(item["has_false_positive"]) for item in empty),
            "positive_runs": len(sequence_runs),
            "longest_positive_miss_streak_observations": max(
                (int(run["longest_miss_streak_observations"]) for run in sequence_runs), default=0,
            ),
        })

    positive_frames = [item for item in frames if bool(item["ground_truth_positive"])]
    empty_frames = [item for item in frames if not bool(item["ground_truth_positive"])]
    eligible_runs = [item for item in runs if int(item["observations"]) >= 2]
    confirmed_runs = [item for item in eligible_runs if bool(item["two_hit_confirmation_available"])]
    totals = {
        key: sum(int(item[key]) for item in frames)
        for key in ("ground_truth_count", "prediction_count", "tp", "fp", "fn")
    }
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sequences": len(by_sequence),
        "contiguous_clips": clips,
        "frames": len(frames),
        "instance_metrics": {**totals, "precision": precision, "recall": recall, "f1": f1},
        "positive_frames": len(positive_frames),
        "positive_frames_with_true_positive": sum(bool(item["has_true_positive"]) for item in positive_frames),
        "positive_frame_hit_rate": (
            sum(bool(item["has_true_positive"]) for item in positive_frames) / len(positive_frames)
            if positive_frames else None
        ),
        "empty_frames": len(empty_frames),
        "empty_frames_with_false_positive": sum(bool(item["has_false_positive"]) for item in empty_frames),
        "empty_frame_false_alarm_rate": (
            sum(bool(item["has_false_positive"]) for item in empty_frames) / len(empty_frames)
            if empty_frames else None
        ),
        "positive_runs": len(runs),
        "positive_runs_with_at_least_two_observations": len(eligible_runs),
        "positive_runs_with_two_hit_confirmation": len(confirmed_runs),
        "two_hit_confirmation_rate": len(confirmed_runs) / len(eligible_runs) if eligible_runs else None,
        "longest_positive_miss_streak_observations": max(
            (int(item["longest_miss_streak_observations"]) for item in runs), default=0,
        ),
        "run_definition": (
            "Scene-level contiguous positive-frame runs; RoLID has no object track IDs, so this does not "
            "claim that detections in two frames are the same physical litter instance."
        ),
        "worst_positive_runs": sorted(
            runs,
            key=lambda item: (
                int(item["longest_miss_streak_observations"]),
                int(item["observations"]),
            ),
            reverse=True,
        )[:50],
        "per_sequence": sorted(
            per_sequence,
            key=lambda item: (
                int(item["longest_positive_miss_streak_observations"]),
                int(item["positive_frames"]),
            ),
            reverse=True,
        ),
    }


def _summarize_positive_run(frames: list[dict], confirmation_window_frames: int) -> dict:
    first_detection = next(
        (int(item["frame_number"]) for item in frames if bool(item["has_true_positive"])), None,
    )
    start = int(frames[0]["frame_number"])
    return {
        "sequence_id": str(frames[0]["sequence_id"]),
        "start_frame": start,
        "end_frame": int(frames[-1]["frame_number"]),
        "observations": len(frames),
        "frames_with_true_positive": sum(bool(item["has_true_positive"]) for item in frames),
        "longest_miss_streak_observations": _longest_false_streak(
            bool(item["has_true_positive"]) for item in frames
        ),
        "first_detection_delay_frames": None if first_detection is None else first_detection - start,
        "two_hit_confirmation_available": _has_confirmation(frames, confirmation_window_frames),
    }


def fingerprint_split(images: list[Path], labels_dir: Path, root: Path) -> str:
    digest = hashlib.sha256()
    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"missing paired label file: {label_path}")
        for kind, path in (("image", image_path), ("label", label_path)):
            relative = path.relative_to(root).as_posix()
            digest.update(f"{kind}\0{relative}\0{sha256_file(path)}\n".encode("utf-8"))
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen litter detection over real consecutive frames, including miss streaks and "
            "scene-level two-hit availability. This is diagnostic evidence, not model selection."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--threshold-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--prediction-label", default="litter")
    parser.add_argument("--max-frame-gap", type=int, default=1)
    parser.add_argument("--confirmation-window-frames", type=int, default=3)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    root = Path(args.dataset_root).resolve()
    threshold_path = Path(args.threshold_report).resolve()
    threshold_payload = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_payload["selected_confidence"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold report selected_confidence must be in (0, 1)")
    report_model = Path(threshold_payload["model"]).resolve()
    if report_model != model_path:
        raise ValueError(f"threshold report model mismatch: {report_model} != {model_path}")
    model_sha = sha256_file(model_path)
    report_model_sha = threshold_payload.get("model_sha256")
    if report_model_sha is not None and str(report_model_sha).lower() != model_sha:
        raise ValueError("threshold report model SHA-256 does not match the supplied model")

    images_dir = root / "images" / args.split
    labels_dir = root / "labels" / args.split
    images = sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"no images in {images_dir}")
    identities = {path.stem: parse_frame_identity(path.stem) for path in images}
    split_fingerprint = fingerprint_split(images, labels_dir, root)
    truth = read_ground_truth(images_dir, labels_dir)
    truth_by_image: dict[str, list[dict]] = defaultdict(list)
    for item in truth:
        truth_by_image[str(item["image_id"])].append(item)

    detector = UltralyticsDetector(
        str(model_path), confidence=threshold, iou=args.nms_iou, image_size=args.image_size,
    )
    frames: list[dict] = []
    prediction_lines: list[str] = []
    latencies_ms: list[float] = []
    for image_path in images:
        started = time.perf_counter()
        detections = detector.predict(str(image_path))
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        predictions = [
            {
                "image_id": image_path.stem,
                "label": item.label,
                "score": float(item.score),
                "bbox_xyxy": [float(value) for value in item.bbox_xyxy],
            }
            for item in detections
            if item.label == args.prediction_label and float(item.score) >= threshold
        ]
        matched = match_frame(truth_by_image[image_path.stem], predictions, args.iou)
        sequence_id, frame_number = identities[image_path.stem]
        frame = {
            "image_id": image_path.stem,
            "sequence_id": sequence_id,
            "frame_number": frame_number,
            **matched,
        }
        frames.append(frame)
        prediction_lines.append(json.dumps({**frame, "predictions": predictions}, ensure_ascii=False))

    temporal = analyze_temporal_frames(
        frames,
        max_frame_gap=args.max_frame_gap,
        confirmation_window_frames=args.confirmation_window_frames,
    )
    output = Path(args.output).resolve()
    predictions_output = output.with_name(f"{output.stem}_per_frame.jsonl")
    predictions_output.parent.mkdir(parents=True, exist_ok=True)
    predictions_output.write_text("\n".join(prediction_lines) + "\n", encoding="utf-8")
    dataset_report = root / "conversion_report.json"
    payload = {
        "schema": "sanitation-temporal-detection-diagnostic/1",
        "scope": "opened_public_split_diagnostic_not_model_selection",
        "model": str(model_path),
        "model_sha256": model_sha,
        "threshold_report": str(threshold_path),
        "threshold_report_sha256": sha256_file(threshold_path),
        "threshold": threshold,
        "threshold_frozen_before_this_analysis": True,
        "dataset_root": str(root),
        "dataset_report_sha256": sha256_file(dataset_report) if dataset_report.is_file() else None,
        "split": args.split,
        "split_content_sha256": split_fingerprint,
        "image_size": args.image_size,
        "iou": args.iou,
        "nms_iou": args.nms_iou,
        "prediction_label": args.prediction_label,
        "max_frame_gap": args.max_frame_gap,
        "confirmation_window_frames": args.confirmation_window_frames,
        "temporal": temporal,
        "host_inference_diagnostic": {
            "frames": len(latencies_ms),
            "mean_ms": statistics.fmean(latencies_ms),
            "median_ms": statistics.median(latencies_ms),
            "p95_ms": percentile(latencies_ms, 0.95),
            "maximum_ms": max(latencies_ms),
            "warning": "Desktop timing includes per-image Python and file I/O; it is not S100P or Qwen-concurrent evidence.",
        },
        "per_frame_predictions": str(predictions_output),
        "per_frame_predictions_sha256": sha256_file(predictions_output),
        "qualified_for_target_vehicle": False,
        "prohibited_use": [
            "do_not_select_model_checkpoint_threshold_image_size_or_augmentation_from_this_opened_split",
            "do_not_treat_scene_level_two_hit_availability_as_physical_object_tracking",
            "do_not_claim_target_vehicle_or_fallen_leaf_performance",
        ],
    }
    payload["diagnostic_id"] = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "diagnostic_id": payload["diagnostic_id"],
        "split_content_sha256": split_fingerprint,
        "temporal": temporal,
        "host_inference_diagnostic": payload["host_inference_diagnostic"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
