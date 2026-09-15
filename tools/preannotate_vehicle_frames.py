from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from sanitation_vision.detectors import _iou
from sanitation_vision.types import Detection
from sanitation_vision.visualize import annotate
from tools.prepare_vehicle_video import sha256_file
from tools.vehicle_annotation_contract import (
    CATEGORIES,
    blind_test_coco,
    resolve_frame_splits,
    validate_manifest_images,
)
from tools.vehicle_inference import (
    SUPPORTED_RUNTIME_BACKENDS,
    SUPPORTED_LEAF_MODEL_PROTOCOLS,
    build_vehicle_detectors,
    vehicle_model_provenance,
)


def polygon_area(points: tuple[tuple[float, float], ...]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def model_input_short_side_px(
    bbox: tuple[float, float, float, float],
    *,
    image_width: int,
    image_height: int,
    input_width: int,
    input_height: int,
) -> float:
    """Return the bbox short side after the detector's aspect-preserving letterbox."""
    if min(image_width, image_height, input_width, input_height) <= 0:
        raise ValueError("image and model input dimensions must be positive")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height")
    scale = min(input_width / image_width, input_height / image_height)
    return min(x2 - x1, y2 - y1) * scale


def review_priority(
    entries: list[dict[str, Any]],
    *,
    quality_flags: list[str] | None = None,
    uncertainty_margin: float = 0.08,
) -> tuple[int, list[str]]:
    """Rank frames for human review without treating model output as truth."""
    reasons: list[str] = []
    priority = 40
    quality_flags = quality_flags or []
    if not entries:
        return 58 if quality_flags else 55, ["hard_negative_candidate"] + [f"quality:{x}" for x in quality_flags]
    if any(item["score"] <= item["threshold"] + uncertainty_margin for item in entries):
        priority = max(priority, 100)
        reasons.append("near_model_threshold")
    short_sides = [
        float(item["model_input_short_side_px"])
        for item in entries
        if item.get("model_input_short_side_px") is not None
    ]
    if any(value <= 6.0 for value in short_sides):
        priority = max(priority, 99)
        reasons.append("tiny_target_le_6_model_input_px")
    elif any(value <= 12.0 for value in short_sides):
        priority = max(priority, 96)
        reasons.append("small_target_le_12_model_input_px")
    if any(item["label"] == "dynamic_obstacle" for item in entries):
        priority = max(priority, 90)
        reasons.append("dynamic_safety_object")
    if len(entries) >= 20:
        priority = max(priority, 85)
        reasons.append("dense_scene")

    leaves = [item for item in entries if item["label"] == "leaf"]
    litter = [item for item in entries if item["label"] == "litter"]
    obstacles = [item for item in entries if item["label"] in {"static_obstacle", "dynamic_obstacle"}]
    if leaves and not any(_iou(leaf["bbox"], search["bbox"]) >= 0.10 for leaf in leaves for search in litter):
        priority = max(priority, 95)
        reasons.append("leaf_without_search_detection")
    if any(_iou(search["bbox"], obstacle["bbox"]) >= 0.25 for search in litter for obstacle in obstacles):
        priority = max(priority, 98)
        reasons.append("litter_obstacle_ambiguity")
    if quality_flags:
        priority = max(priority, 75)
        reasons.extend(f"quality:{flag}" for flag in quality_flags)
    if not reasons:
        reasons.append("representative_positive")
        priority = max(priority, 65)
    return priority, reasons


def apply_temporal_dropout_priorities(
    review_rows: list[dict[str, Any]],
    frame_entries: dict[str, list[dict[str, Any]]],
    *,
    maximum_neighbor_gap_s: float,
) -> int:
    """Prioritize A-positive/B-missing/C-positive frames within one capture group.

    This is an annotation-review heuristic, not truth and not a tracking metric. It
    intentionally runs only after test frames have already been excluded.
    """
    if maximum_neighbor_gap_s <= 0.0:
        raise ValueError("maximum temporal neighbor gap must be positive")
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in review_rows:
        if row.get("split") == "test":
            raise ValueError("test frames must never enter temporal active-learning review")
        by_group.setdefault(str(row["capture_group"]), []).append(row)
    prioritized = 0
    for rows in by_group.values():
        rows.sort(key=lambda item: (float(item["timestamp_s"]), str(item["source_image_id"])))
        for index in range(1, len(rows) - 1):
            previous, current, following = rows[index - 1 : index + 2]
            if (
                float(current["timestamp_s"]) - float(previous["timestamp_s"])
                > maximum_neighbor_gap_s
                or float(following["timestamp_s"]) - float(current["timestamp_s"])
                > maximum_neighbor_gap_s
            ):
                continue
            previous_labels = {
                str(item["label"])
                for item in frame_entries.get(str(previous["source_image_id"]), [])
            }
            current_labels = {
                str(item["label"])
                for item in frame_entries.get(str(current["source_image_id"]), [])
            }
            following_labels = {
                str(item["label"])
                for item in frame_entries.get(str(following["source_image_id"]), [])
            }
            dropout_labels = sorted((previous_labels & following_labels) - current_labels)
            if not dropout_labels:
                continue
            reasons = [value for value in str(current["reasons"]).split(";") if value]
            for label in dropout_labels:
                reason = f"temporal_one_frame_dropout:{label}"
                if reason not in reasons:
                    reasons.append(reason)
            current["reasons"] = ";".join(reasons)
            current["priority"] = max(int(current["priority"]), 97)
            prioritized += 1
    return prioritized


def review_risk_score(reasons: str | list[str]) -> int:
    """Provide a deterministic tie-break when broad low-floor rules all score 100."""
    values = reasons.split(";") if isinstance(reasons, str) else list(reasons)
    weights = {
        "litter_obstacle_ambiguity": 60,
        "tiny_target_le_6_model_input_px": 50,
        "dynamic_safety_object": 35,
        "small_target_le_12_model_input_px": 30,
        "leaf_without_search_detection": 20,
        "dense_scene": 10,
        "near_model_threshold": 5,
        "hard_negative_candidate": 5,
        "representative_positive": 1,
    }
    score = 0
    for reason in set(values):
        if reason.startswith("temporal_one_frame_dropout:"):
            score += 55
        elif reason.startswith("quality:"):
            score += 15
        else:
            score += weights.get(reason, 0)
    return score


def _coco_annotation(
    annotation_id: int,
    image_id: int,
    detection: Detection,
    source_model: str,
) -> dict[str, Any]:
    x1, y1, x2, y2 = detection.bbox_xyxy
    width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
    segmentation = []
    if len(detection.polygon) >= 3:
        segmentation = [[coordinate for point in detection.polygon for coordinate in point]]
    area = polygon_area(detection.polygon) if segmentation else width * height
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": CATEGORIES[detection.label],
        "bbox": [x1, y1, width, height],
        "area": area,
        "segmentation": segmentation,
        "iscrowd": 0,
        "score": detection.score,
        "source_model": source_model,
        "review_status": "unreviewed_model_suggestion",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate traceable COCO prelabels and a human-review queue for target-vehicle frames"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--group-splits", help="Final capture_group split JSON; prevents any preannotation of frozen test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--litter-model", required=True)
    parser.add_argument("--leaf-model", required=True)
    parser.add_argument("--obstacle-model", required=True)
    parser.add_argument("--litter-threshold", type=float, default=0.11)
    parser.add_argument("--leaf-threshold", type=float, default=0.03)
    parser.add_argument("--obstacle-threshold", type=float, default=0.20)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--runtime-backend",
        choices=SUPPORTED_RUNTIME_BACKENDS,
        default="ultralytics",
        help="Use s100p-hbm on the board to freeze thresholds for the final compiled artifacts",
    )
    parser.add_argument(
        "--leaf-model-protocol",
        choices=SUPPORTED_LEAF_MODEL_PROTOCOLS,
        default="yolo-seg",
    )
    parser.add_argument("--uncertainty-margin", type=float, default=0.08)
    parser.add_argument(
        "--temporal-neighbor-gap-s",
        type=float,
        default=2.0,
        help="Maximum A-B and B-C gaps for one-frame dropout review; test groups remain excluded",
    )
    parser.add_argument("--preview-count", type=int, default=30)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "sanitation-target-capture/1":
        raise SystemExit(f"Unsupported capture manifest schema: {manifest.get('schema')}")
    group_splits_path = Path(args.group_splits).resolve() if args.group_splits else None
    group_splits = json.loads(group_splits_path.read_text(encoding="utf-8")) if group_splits_path else None
    try:
        frame_splits = resolve_frame_splits(manifest, group_splits)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    output = Path(args.output).resolve()
    coco_path = output / "prelabels_coco.json"
    blind_test_path = output / "blind_test_annotation_coco.json"
    existing_outputs = [path for path in (coco_path, blind_test_path) if path.exists()]
    if existing_outputs:
        raise SystemExit(f"Refusing to overwrite existing annotation package: {existing_outputs[0]}")
    output.mkdir(parents=True, exist_ok=True)

    blind_coco = blind_test_coco(manifest, frame_splits)
    try:
        verified_images = validate_manifest_images(
            manifest,
            root,
            frame_splits,
            include_splits={"train", "val", "unassigned", "test"},
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    specs = [
        ("litter_search", Path(args.litter_model).resolve(), args.litter_threshold, 500),
        ("leaf_coverage", Path(args.leaf_model).resolve(), args.leaf_threshold, 500),
        ("obstacle_semantic", Path(args.obstacle_model).resolve(), args.obstacle_threshold, 2000),
    ]
    for _, path, threshold, _ in specs:
        if not path.is_file():
            raise SystemExit(f"Missing model: {path}")
        if not 0.0 < threshold < 1.0:
            raise SystemExit("all model thresholds must be between zero and one")
    detectors = build_vehicle_detectors(
        specs,
        runtime_backend=args.runtime_backend,
        nms_iou=args.nms_iou,
        image_size=args.image_size,
        leaf_model_protocol=args.leaf_model_protocol,
    )
    thresholds = {name: threshold for name, _, threshold, _ in specs}

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    frame_review_entries: dict[str, list[dict[str, Any]]] = {}
    skipped_test = 0
    annotation_id = 1
    per_model_detections = {name: 0 for name in detectors}
    frame_detections: dict[str, list[Detection]] = {}
    for frame in manifest["frames"]:
        split = frame_splits[str(frame["image_id"])]
        if split == "test":
            skipped_test += 1
            continue
        image_path = verified_images[str(frame["image_id"])]
        image_numeric_id = len(coco_images) + 1
        coco_images.append(
            {
                "id": image_numeric_id,
                "file_name": str(image_path.relative_to(root).as_posix()),
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": frame["capture_group"],
                "split": split,
                "source_image_id": frame["image_id"],
                "sha256": frame["sha256"],
                "timestamp_s": frame["timestamp_s"],
                "review_status": "unreviewed",
            }
        )
        entries: list[dict[str, Any]] = []
        flattened: list[Detection] = []
        for model_name, detector in detectors.items():
            detections = detector.predict(str(image_path))
            for detection in detections:
                if detection.label not in CATEGORIES:
                    continue
                flattened.append(detection)
                per_model_detections[model_name] += 1
                entries.append(
                    {
                        "label": detection.label,
                        "score": detection.score,
                        "threshold": thresholds[model_name],
                        "bbox": detection.bbox_xyxy,
                        "model_input_short_side_px": model_input_short_side_px(
                            detection.bbox_xyxy,
                            image_width=int(frame["width"]),
                            image_height=int(frame["height"]),
                            input_width=args.image_size,
                            input_height=args.image_size,
                        ),
                        "source_model": model_name,
                    }
                )
                coco_annotations.append(
                    _coco_annotation(annotation_id, image_numeric_id, detection, model_name)
                )
                annotation_id += 1
        priority, reasons = review_priority(
            entries,
            quality_flags=list(frame.get("quality_flags", [])),
            uncertainty_margin=args.uncertainty_margin,
        )
        frame_detections[frame["image_id"]] = flattened
        frame_review_entries[str(frame["image_id"])] = entries
        review_rows.append(
            {
                "priority": priority,
                "source_image_id": frame["image_id"],
                "image": frame["image"],
                "capture_group": frame["capture_group"],
                "split": split,
                "timestamp_s": frame["timestamp_s"],
                "detection_count": len(entries),
                "labels": ";".join(sorted({item["label"] for item in entries})),
                "reasons": ";".join(reasons),
                "review_status": "pending",
            }
        )

    try:
        temporal_dropout_frames = apply_temporal_dropout_priorities(
            review_rows,
            frame_review_entries,
            maximum_neighbor_gap_s=args.temporal_neighbor_gap_s,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for row in review_rows:
        row["risk_score"] = review_risk_score(str(row["reasons"]))
    review_rows.sort(
        key=lambda item: (
            -int(item["priority"]),
            -int(item["risk_score"]),
            item["capture_group"],
            item["timestamp_s"],
        )
    )
    model_provenance = vehicle_model_provenance(
        specs,
        runtime_backend=args.runtime_backend,
        detectors=detectors,
        leaf_model_protocol=args.leaf_model_protocol,
    )
    coco = {
        "info": {
            "description": "UNREVIEWED sanitation vehicle model suggestions; import into CVAT/COCO tooling and correct manually",
            "version": "1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture_dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
            "group_splits_sha256": sha256_file(group_splits_path) if group_splits_path else None,
            "model_provenance": model_provenance,
            "ground_truth": False,
        },
        "licenses": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "sanitation"}
            for name, category_id in CATEGORIES.items()
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    # Publish the two packages only after every model prediction and input-integrity
    # check has succeeded, so a failed run cannot leave a misleading partial pair.
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    blind_test_path.write_text(
        json.dumps(blind_coco, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fieldnames = list(review_rows[0].keys()) if review_rows else [
        "priority", "source_image_id", "image", "capture_group", "split", "timestamp_s",
        "detection_count", "labels", "reasons", "review_status",
        "risk_score",
    ]
    with (output / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(review_rows)

    preview_root = output / "review_previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    frame_by_id = {frame["image_id"]: frame for frame in manifest["frames"]}
    for rank, row in enumerate(review_rows[: max(0, args.preview_count)]):
        frame = frame_by_id[row["source_image_id"]]
        image_path = (root / frame["image"]).resolve()
        detections = frame_detections[row["source_image_id"]]
        projected = []
        for detection in detections:
            kind = "litter"
            if detection.label == "static_obstacle":
                kind = "static"
            elif detection.label == "dynamic_obstacle":
                kind = "dynamic"
            projected.append({**detection.to_dict(), "map_kind": kind})
        annotate(str(image_path), str(preview_root / f"{rank:04d}_{image_path.name}"), detections, projected)

    summary = {
        "capture_dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
        "images_preannotated": len(coco_images),
        "test_images_skipped": skipped_test,
        "blind_test_annotation_images": len(blind_coco["images"]),
        "blind_test_model_inference_run": False,
        "blind_test_annotation_package": blind_test_path.name,
        "annotations": len(coco_annotations),
        "per_model_detections": per_model_detections,
        "pending_review": len(review_rows),
        "hard_negative_candidates": sum("hard_negative_candidate" in row["reasons"] for row in review_rows),
        "tiny_target_review_frames": sum(
            "tiny_target_le_6_model_input_px" in row["reasons"] for row in review_rows
        ),
        "small_target_review_frames": sum(
            "small_target_le_12_model_input_px" in row["reasons"] for row in review_rows
        ),
        "temporal_one_frame_dropout_review_frames": temporal_dropout_frames,
        "temporal_neighbor_gap_s": args.temporal_neighbor_gap_s,
        "review_sort_policy": "priority_desc_then_risk_score_desc_then_capture_group_and_timestamp",
        "model_provenance": model_provenance,
        "group_splits_sha256": sha256_file(group_splits_path) if group_splits_path else None,
        "policy": "All annotations are unreviewed suggestions. Test groups are skipped to prevent annotation/model-selection leakage.",
    }
    (output / "preannotation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
