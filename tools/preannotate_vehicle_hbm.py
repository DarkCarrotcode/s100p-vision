from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable

from cleaner_vision.backends.s100p_hbm_backend import S100PHbmBackend
from tools.vehicle_annotation_contract import (
    CATEGORIES,
    blind_test_coco,
    resolve_frame_splits,
    sha256_file,
    validate_manifest_images,
)


MODEL_CONFIG_SCHEMA = "cleaner.vision-hbm-preannotation-models/1.0"
PRELABEL_SCHEMA = "cleaner.vision-hbm-prelabels-coco/1.0"
SUMMARY_SCHEMA = "cleaner.vision-hbm-preannotation-summary/1.0"
INFERENCE_RECORD_SCHEMA = "cleaner.vision-hbm-preannotation-record/1.0"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class HbmModelSpec:
    role: str
    path: Path
    sha256: str
    class_names: tuple[str, ...]
    included_class_names: tuple[str, ...]
    label_map: dict[str, str]
    confidence: float
    nms_iou: float
    segmentation: bool
    letterbox_pad_value: int
    max_detections: int


def _exact_dict(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} fields are incomplete or unknown")
    return value


def parse_model_specs(payload: dict[str, Any], config_dir: Path) -> tuple[HbmModelSpec, ...]:
    top = _exact_dict(
        payload,
        {"schema", "status", "models", "coverage_gaps", "notes"},
        "HBM preannotation config",
    )
    if top["schema"] != MODEL_CONFIG_SCHEMA:
        raise ValueError("unsupported HBM preannotation config schema")
    if not isinstance(top["status"], str) or not top["status"].strip():
        raise ValueError("HBM preannotation config status must be non-empty")
    for field in ("coverage_gaps", "notes"):
        if not isinstance(top[field], list) or any(
            not isinstance(item, str) or not item.strip() for item in top[field]
        ):
            raise ValueError(f"{field} must be a string list")
    if not isinstance(top["models"], list) or not top["models"]:
        raise ValueError("at least one HBM preannotation model is required")

    fields = {
        "role", "path", "sha256", "class_names", "included_class_names",
        "label_map", "confidence", "nms_iou", "segmentation",
        "letterbox_pad_value", "max_detections",
    }
    result: list[HbmModelSpec] = []
    seen_roles: set[str] = set()
    for index, raw in enumerate(top["models"]):
        row = _exact_dict(raw, fields, f"model[{index}]")
        role = str(row["role"]).strip()
        if not role or role in seen_roles:
            raise ValueError("model roles must be non-empty and unique")
        seen_roles.add(role)
        names = tuple(str(item).strip() for item in row["class_names"])
        included = tuple(str(item).strip() for item in row["included_class_names"])
        if not names or any(not item for item in names) or len(set(names)) != len(names):
            raise ValueError(f"{role} class_names must be unique and non-empty")
        if (
            not included
            or any(not item for item in included)
            or len(set(included)) != len(included)
            or any(item not in names for item in included)
        ):
            raise ValueError(f"{role} included_class_names must be a unique subset")
        label_map = row["label_map"]
        if not isinstance(label_map, dict) or set(label_map) != set(included):
            raise ValueError(f"{role} label_map must exactly cover included classes")
        normalized_map = {str(key): str(value) for key, value in label_map.items()}
        if any(value not in CATEGORIES for value in normalized_map.values()):
            raise ValueError(f"{role} label_map contains an unsupported target label")
        digest = str(row["sha256"]).lower()
        if not _SHA256.fullmatch(digest):
            raise ValueError(f"{role} sha256 must be 64 lowercase hexadecimal characters")
        confidence = row["confidence"]
        nms_iou = row["nms_iou"]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 < float(value) < 1.0
            for value in (confidence, nms_iou)
        ):
            raise ValueError(f"{role} confidence and nms_iou must be finite in (0, 1)")
        if type(row["segmentation"]) is not bool:
            raise ValueError(f"{role} segmentation must be boolean")
        pad = row["letterbox_pad_value"]
        maximum = row["max_detections"]
        if not isinstance(pad, int) or isinstance(pad, bool) or not 0 <= pad <= 255:
            raise ValueError(f"{role} letterbox_pad_value must be a byte")
        if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum <= 0:
            raise ValueError(f"{role} max_detections must be positive")
        path = Path(str(row["path"]))
        if not path.is_absolute():
            path = config_dir / path
        result.append(HbmModelSpec(
            role=role,
            path=path.resolve(),
            sha256=digest,
            class_names=names,
            included_class_names=included,
            label_map=normalized_map,
            confidence=float(confidence),
            nms_iou=float(nms_iou),
            segmentation=row["segmentation"],
            letterbox_pad_value=pad,
            max_detections=maximum,
        ))
    return tuple(result)


def _polygon_area(points: tuple[tuple[float, float], ...]) -> float:
    if len(points) < 3:
        return 0.0
    return abs(sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )) / 2.0


def _checked_timing(value: Any, role: str) -> dict[str, float]:
    required = {"preprocess", "inference", "postprocess", "total"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{role} returned an incomplete timing record")
    result = {key: float(value[key]) for key in required}
    if any(not math.isfinite(item) or item < 0.0 for item in result.values()):
        raise ValueError(f"{role} returned invalid timing values")
    if result["total"] + 1e-6 < sum(result[key] for key in required - {"total"}):
        raise ValueError(f"{role} total timing is smaller than its stages")
    return result


def _build_backends(
    specs: tuple[HbmModelSpec, ...],
    backend_factory: Callable[..., Any],
) -> dict[str, Any]:
    backends: dict[str, Any] = {}
    for spec in specs:
        if not spec.path.is_file():
            raise ValueError(f"HBM model is missing: {spec.path}")
        actual = sha256_file(spec.path)
        if actual != spec.sha256:
            raise ValueError(
                f"HBM model hash changed for {spec.role}: expected={spec.sha256}, actual={actual}"
            )
        backends[spec.role] = backend_factory(
            spec.path,
            class_names=spec.class_names,
            included_class_names=spec.included_class_names,
            confidence=spec.confidence,
            nms_iou=spec.nms_iou,
            segmentation=spec.segmentation,
            letterbox_pad_value=spec.letterbox_pad_value,
            max_detections=spec.max_detections,
        )
    return backends


def generate_hbm_preannotations(
    manifest: dict[str, Any],
    frame_splits: dict[str, str],
    capture_root: Path,
    specs: tuple[HbmModelSpec, ...],
    *,
    backend_factory: Callable[..., Any] = S100PHbmBackend,
) -> dict[str, Any]:
    """Run hash-locked HBM suggestions on train/val while never opening test in a backend."""
    if manifest.get("schema") != "sanitation-target-capture/1":
        raise ValueError("unsupported capture manifest schema")
    if not specs:
        raise ValueError("at least one HBM model spec is required")
    if any(value not in {"train", "val", "test"} for value in frame_splits.values()):
        raise ValueError("HBM preannotation requires final train/val/test assignments")
    # This completes before model construction. A tampered test frame therefore
    # fails the run without exposing it to any detector or producing partial output.
    verified = validate_manifest_images(
        manifest,
        capture_root,
        frame_splits,
        include_splits={"train", "val", "test"},
    )
    blind = blind_test_coco(manifest, frame_splits)
    if not blind["images"]:
        raise ValueError("at least one frozen test frame is required")
    backends = _build_backends(specs, backend_factory)

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    counts = {spec.role: 0 for spec in specs}
    timings = {
        spec.role: {key: [] for key in ("preprocess", "inference", "postprocess", "total")}
        for spec in specs
    }
    specs_by_role = {spec.role: spec for spec in specs}
    test_skipped = 0
    for frame in manifest.get("frames", []):
        source = str(frame["image_id"])
        split = frame_splits[source]
        if split == "test":
            test_skipped += 1
            continue
        width = int(frame["width"])
        height = int(frame["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"image {source} dimensions must be positive")
        image_id = len(images) + 1
        images.append({
            "id": image_id,
            "file_name": str(frame["image"]),
            "width": width,
            "height": height,
            "capture_group": str(frame["capture_group"]),
            "split": split,
            "source_image_id": source,
            "sha256": str(frame["sha256"]),
            "timestamp_s": float(frame["timestamp_s"]),
            "review_status": "unreviewed",
        })
        record_models: list[dict[str, Any]] = []
        reasons: set[str] = set()
        labels: set[str] = set()
        detection_count = 0
        for role, backend in backends.items():
            spec = specs_by_role[role]
            candidates, raw_timing = backend.predict(verified[source])
            timing = _checked_timing(raw_timing, role)
            for key, value in timing.items():
                timings[role][key].append(value)
            record_detections: list[dict[str, Any]] = []
            for candidate in candidates:
                candidate.validate()
                if candidate.class_name not in spec.label_map:
                    raise ValueError(
                        f"{role} returned class not permitted by label_map: {candidate.class_name}"
                    )
                if candidate.score + 1e-12 < spec.confidence:
                    raise ValueError(f"{role} returned a detection below its inference floor")
                x1, y1, x2, y2 = (float(item) for item in candidate.bbox_xyxy_px)
                if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
                    raise ValueError(f"{role} returned an out-of-image bbox for {source}")
                target_label = spec.label_map[candidate.class_name]
                polygon = tuple(
                    (float(point[0]), float(point[1]))
                    for point in candidate.polygon_xy_px
                )
                segmentation = (
                    [[coordinate for point in polygon for coordinate in point]]
                    if len(polygon) >= 3 else []
                )
                box_width = x2 - x1
                box_height = y2 - y1
                annotation = {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": CATEGORIES[target_label],
                    "bbox": [x1, y1, box_width, box_height],
                    "area": _polygon_area(polygon) if segmentation else box_width * box_height,
                    "segmentation": segmentation,
                    "iscrowd": 0,
                    "score": float(candidate.score),
                    "source_model": role,
                    "source_class": candidate.class_name,
                    "model_sha256": spec.sha256,
                    "review_status": "unreviewed_model_suggestion",
                }
                annotations.append(annotation)
                record_detections.append({
                    "target_label": target_label,
                    "source_class": candidate.class_name,
                    "score": float(candidate.score),
                    "bbox_xyxy_px": [x1, y1, x2, y2],
                    "polygon_xy_px": [list(point) for point in polygon],
                })
                counts[role] += 1
                detection_count += 1
                labels.add(target_label)
                if target_label != "litter" and not segmentation:
                    reasons.add(f"missing_polygon:{target_label}")
                if candidate.score <= spec.confidence + 0.05:
                    reasons.add(f"near_inference_floor:{role}")
            record_models.append({
                "role": role,
                "model_sha256": spec.sha256,
                "timing_ms": timing,
                "detections": record_detections,
            })
        if not detection_count:
            reasons.add("hard_negative_or_model_miss_review")
        if labels & {"static_obstacle", "dynamic_obstacle"}:
            reasons.add("safety_obstacle_review")
        if labels & {"litter", "leaf"} and labels & {"static_obstacle", "dynamic_obstacle"}:
            reasons.add("cleaning_obstacle_ambiguity")
        priority = 100 if any(item.startswith("missing_polygon:") for item in reasons) else 70
        if "cleaning_obstacle_ambiguity" in reasons:
            priority = max(priority, 98)
        if "safety_obstacle_review" in reasons:
            priority = max(priority, 95)
        if any(item.startswith("near_inference_floor:") for item in reasons):
            priority = max(priority, 92)
        if "hard_negative_or_model_miss_review" in reasons:
            priority = max(priority, 85)
        review_rows.append({
            "priority": priority,
            "source_image_id": source,
            "image": str(frame["image"]),
            "capture_group": str(frame["capture_group"]),
            "split": split,
            "timestamp_s": float(frame["timestamp_s"]),
            "detection_count": detection_count,
            "labels": ";".join(sorted(labels)),
            "reasons": ";".join(sorted(reasons)),
            "review_status": "pending",
        })
        records.append({
            "schema": INFERENCE_RECORD_SCHEMA,
            "source_image_id": source,
            "image": str(frame["image"]),
            "image_sha256": str(frame["sha256"]),
            "split": split,
            "models": record_models,
            "ground_truth": False,
            "motion_authorized": False,
        })
    review_rows.sort(key=lambda row: (-int(row["priority"]), str(row["capture_group"]), float(row["timestamp_s"])))
    if not images:
        raise ValueError("train/val partition contains no images")

    def timing_summary(values: list[float]) -> dict[str, float | int | None]:
        ordered = sorted(values)
        if not ordered:
            return {"count": 0, "mean_ms": None, "p95_ms": None, "max_ms": None}
        return {
            "count": len(ordered),
            "mean_ms": sum(ordered) / len(ordered),
            "p95_ms": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
            "max_ms": ordered[-1],
        }

    provenance = [{
        "role": spec.role,
        "path": str(spec.path),
        "sha256": spec.sha256,
        "class_names": list(spec.class_names),
        "included_class_names": list(spec.included_class_names),
        "label_map": spec.label_map,
        "confidence": spec.confidence,
        "nms_iou": spec.nms_iou,
        "segmentation": spec.segmentation,
        "letterbox_pad_value": spec.letterbox_pad_value,
        "max_detections": spec.max_detections,
    } for spec in specs]
    coco = {
        "info": {
            "schema": PRELABEL_SCHEMA,
            "description": "UNREVIEWED S100P HBM suggestions for train/val only",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture_dataset_fingerprint_sha256": manifest.get("dataset_fingerprint_sha256"),
            "model_provenance": provenance,
            "test_model_inference_run": False,
            "ground_truth": False,
            "motion_authorized": False,
        },
        "licenses": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "sanitation"}
            for name, category_id in CATEGORIES.items()
        ],
        "images": images,
        "annotations": annotations,
    }
    summary = {
        "schema": SUMMARY_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "capture_dataset_fingerprint_sha256": manifest.get("dataset_fingerprint_sha256"),
        "images_preannotated": len(images),
        "test_images_skipped": test_skipped,
        "blind_test_annotation_images": len(blind["images"]),
        "blind_test_model_inference_run": False,
        "annotations": len(annotations),
        "per_model_detections": counts,
        "timing_ms": {
            role: {key: timing_summary(values) for key, values in stages.items()}
            for role, stages in timings.items()
        },
        "hard_negative_or_model_miss_candidates": sum(
            "hard_negative_or_model_miss_review" in row["reasons"] for row in review_rows
        ),
        "ground_truth": False,
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }
    return {
        "prelabels_coco": coco,
        "blind_test_coco": blind,
        "inference_records": records,
        "review_rows": review_rows,
        "summary": summary,
    }


def publish_outputs(output: Path, result: dict[str, Any]) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite HBM preannotation output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".partial.", dir=output.parent))
    try:
        (temporary / "prelabels_coco.json").write_text(
            json.dumps(result["prelabels_coco"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (temporary / "blind_test_annotation_coco.json").write_text(
            json.dumps(result["blind_test_coco"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with (temporary / "inference_records.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for record in result["inference_records"]:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        rows = result["review_rows"]
        fields = [
            "priority", "source_image_id", "image", "capture_group", "split",
            "timestamp_s", "detection_count", "labels", "reasons", "review_status",
        ]
        with (temporary / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary = dict(result["summary"])
        summary["artifacts"] = {
            name: {
                "sha256": sha256_file(temporary / name),
                "bytes": (temporary / name).stat().st_size,
            }
            for name in (
                "prelabels_coco.json", "blind_test_annotation_coco.json",
                "inference_records.jsonl", "review_queue.csv",
            )
        }
        (temporary / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        temporary.replace(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate hash-locked S100P HBM prelabels for train/val without opening test in a model"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.capture_manifest).resolve()
    splits_path = Path(args.group_splits).resolve()
    config_path = Path(args.model_config).resolve()
    output = Path(args.output).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        group_splits = json.loads(splits_path.read_text(encoding="utf-8"))
        frame_splits = resolve_frame_splits(manifest, group_splits)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        specs = parse_model_specs(config, config_path.parent)
        result = generate_hbm_preannotations(
            manifest, frame_splits, manifest_path.parent, specs,
        )
        result["prelabels_coco"]["info"]["capture_manifest_sha256"] = sha256_file(manifest_path)
        result["prelabels_coco"]["info"]["group_splits_sha256"] = sha256_file(splits_path)
        result["prelabels_coco"]["info"]["model_config_sha256"] = sha256_file(config_path)
        result["summary"].update({
            "capture_manifest_sha256": sha256_file(manifest_path),
            "group_splits_sha256": sha256_file(splits_path),
            "model_config_sha256": sha256_file(config_path),
        })
        publish_outputs(output, result)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({
        "output": str(output),
        "images_preannotated": result["summary"]["images_preannotated"],
        "test_images_skipped": result["summary"]["test_images_skipped"],
        "annotations": result["summary"]["annotations"],
        "ground_truth": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
