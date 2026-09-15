from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

from tools.prepare_vehicle_video import sha256_file


CLASS_NAMES = ("litter", "leaf", "static_obstacle", "dynamic_obstacle")
VALID_SPLITS = {"train", "val", "test"}
REVIEW_SIGNOFF_SCHEMA = "sanitation-review-signoff/2"
DATASET_RELEASE_SCHEMA = "sanitation-reviewed-yolo-release/2"
MIN_POLYGON_AREA_PX2 = 1.0


class DatasetValidationError(ValueError):
    pass


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def annotation_review_digest(annotations: list[dict[str, Any]]) -> str:
    """Bind a human signoff to the exact per-frame reviewed annotations."""
    records = []
    for annotation in annotations:
        records.append(
            {
                "id": annotation.get("id"),
                "category_id": annotation.get("category_id"),
                "segmentation": annotation.get("segmentation"),
                "bbox": annotation.get("bbox"),
                "distance_m": annotation.get("distance_m"),
                "iscrowd": annotation.get("iscrowd", 0),
            }
        )
    records.sort(key=lambda row: canonical_sha256(row))
    return canonical_sha256(records)


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    epsilon: float = 1e-9,
) -> bool:
    return (
        abs(_orientation(start, end, point)) <= epsilon
        and min(start[0], end[0]) - epsilon <= point[0] <= max(start[0], end[0]) + epsilon
        and min(start[1], end[1]) - epsilon <= point[1] <= max(start[1], end[1]) + epsilon
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
    *,
    epsilon: float = 1e-9,
) -> bool:
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ((ab_c > epsilon and ab_d < -epsilon) or (ab_c < -epsilon and ab_d > epsilon)) and (
        (cd_a > epsilon and cd_b < -epsilon) or (cd_a < -epsilon and cd_b > epsilon)
    ):
        return True
    return (
        _point_on_segment(c, a, b, epsilon=epsilon)
        or _point_on_segment(d, a, b, epsilon=epsilon)
        or _point_on_segment(a, c, d, epsilon=epsilon)
        or _point_on_segment(b, c, d, epsilon=epsilon)
    )


def _validated_polygon(
    annotation_id: Any,
    raw_polygon: Any,
    width: int,
    height: int,
) -> list[float]:
    if not isinstance(raw_polygon, list) or len(raw_polygon) < 6 or len(raw_polygon) % 2:
        raise DatasetValidationError(f"annotation {annotation_id} lacks a valid polygon")
    try:
        values = [float(value) for value in raw_polygon]
    except (TypeError, ValueError) as error:
        raise DatasetValidationError(f"annotation {annotation_id} has non-numeric polygon coordinates") from error
    if not all(math.isfinite(value) for value in values):
        raise DatasetValidationError(f"annotation {annotation_id} has non-finite polygon coordinates")
    points = list(zip(values[0::2], values[1::2]))
    if len(points) > 3 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3 or len(set(points)) < 3:
        raise DatasetValidationError(f"annotation {annotation_id} has fewer than three distinct polygon vertices")
    if any(points[index] == points[(index + 1) % len(points)] for index in range(len(points))):
        raise DatasetValidationError(f"annotation {annotation_id} has duplicate consecutive polygon vertices")
    for x, y in points:
        if x < 0.0 or x > width or y < 0.0 or y > height:
            raise DatasetValidationError(
                f"annotation {annotation_id} polygon coordinate ({x}, {y}) is outside {width}x{height}"
            )
    edge_count = len(points)
    for left in range(edge_count):
        a, b = points[left], points[(left + 1) % edge_count]
        for right in range(left + 1, edge_count):
            if right == left or right == left + 1 or (left == 0 and right == edge_count - 1):
                continue
            c, d = points[right], points[(right + 1) % edge_count]
            if _segments_intersect(a, b, c, d):
                raise DatasetValidationError(f"annotation {annotation_id} polygon self-intersects")
    signed_twice_area = sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )
    if abs(signed_twice_area) / 2.0 < MIN_POLYGON_AREA_PX2:
        raise DatasetValidationError(
            f"annotation {annotation_id} polygon area is below {MIN_POLYGON_AREA_PX2:g} px^2"
        )
    return [coordinate for point in points for coordinate in point]


def _validated_polygons(annotation: dict[str, Any], width: int, height: int) -> list[list[float]]:
    segmentation = annotation.get("segmentation", [])
    if not isinstance(segmentation, list):
        raise DatasetValidationError(f"annotation {annotation.get('id')} must use polygon segmentation, not RLE")
    polygons = [
        _validated_polygon(annotation.get("id"), raw_polygon, width, height)
        for raw_polygon in segmentation
    ]
    if not polygons:
        raise DatasetValidationError(f"annotation {annotation.get('id')} has no segmentation polygon")
    return polygons


def _polygon_area(polygon: list[float]) -> float:
    points = list(zip(polygon[0::2], polygon[1::2]))
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def _normalized_annotation(
    annotation: dict[str, Any],
    polygons: list[list[float]],
) -> dict[str, Any]:
    coordinates = [coordinate for polygon in polygons for coordinate in polygon]
    xs, ys = coordinates[0::2], coordinates[1::2]
    normalized = {
        key: value
        for key, value in annotation.items()
        if key not in {"bbox", "area", "score", "source_model", "review_status"}
    }
    normalized.update(
        {
            "segmentation": polygons,
            "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
            "area": sum(_polygon_area(polygon) for polygon in polygons),
            "iscrowd": 0,
        }
    )
    return normalized


def _polygon_rows(
    polygons: list[list[float]],
    width: int,
    height: int,
    class_index: int,
) -> list[str]:
    rows: list[str] = []
    for polygon in polygons:
        coordinates = []
        for index in range(0, len(polygon), 2):
            x = float(polygon[index]) / width
            y = float(polygon[index + 1]) / height
            coordinates.extend((x, y))
        rows.append(str(class_index) + " " + " ".join(f"{value:.7f}" for value in coordinates))
    return rows


def validate_release_inputs(
    capture: dict[str, Any],
    coco: dict[str, Any],
    signoff: dict[str, Any],
    group_splits: dict[str, str],
    root: Path,
) -> dict[str, Any]:
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if signoff.get("schema") != REVIEW_SIGNOFF_SCHEMA:
        raise DatasetValidationError(
            f"review signoff schema must be {REVIEW_SIGNOFF_SCHEMA}; regenerate it from the final reviewed COCO"
        )
    if signoff.get("dataset_fingerprint_sha256") != fingerprint:
        raise DatasetValidationError("review signoff fingerprint does not match capture manifest")
    signoffs = signoff.get("images", {})
    frames: dict[str, dict[str, Any]] = {}
    for frame in capture.get("frames", []):
        source = str(frame["image_id"])
        if source in frames:
            raise DatasetValidationError(f"duplicate capture image_id: {source}")
        try:
            width, height = int(frame["width"]), int(frame["height"])
        except (KeyError, TypeError, ValueError) as error:
            raise DatasetValidationError(f"frame {source} has invalid dimensions") from error
        if width <= 0 or height <= 0:
            raise DatasetValidationError(f"frame {source} has invalid dimensions")
        frames[source] = frame
    if not frames:
        raise DatasetValidationError("capture manifest contains no frames")
    if set(signoffs) != set(frames):
        missing = sorted(set(frames) - set(signoffs))
        extra = sorted(set(signoffs) - set(frames))
        raise DatasetValidationError(f"review signoff frame mismatch; missing={missing}, extra={extra}")
    capture_groups = {str(frame["capture_group"]) for frame in frames.values()}
    missing_groups = sorted(capture_groups - set(group_splits))
    if missing_groups:
        raise DatasetValidationError(f"capture groups have no split assignment: {missing_groups}")
    extra_groups = sorted(set(group_splits) - capture_groups)
    if extra_groups:
        raise DatasetValidationError(f"group split file has unknown capture groups: {extra_groups}")
    if any(value not in VALID_SPLITS for value in group_splits.values()):
        raise DatasetValidationError("group split values must be train, val or test")
    images_by_source: dict[str, dict[str, Any]] = {}
    numeric_image_ids: set[int] = set()
    for image in coco.get("images", []):
        source_id = str(image.get("source_image_id", ""))
        numeric_id = int(image["id"])
        if numeric_id in numeric_image_ids:
            raise DatasetValidationError(f"duplicate COCO numeric image id: {numeric_id}")
        numeric_image_ids.add(numeric_id)
        if source_id in images_by_source:
            raise DatasetValidationError(f"duplicate COCO source_image_id: {source_id}")
        images_by_source[source_id] = image
    if set(images_by_source) != set(frames):
        missing = sorted(set(frames) - set(images_by_source))
        extra = sorted(set(images_by_source) - set(frames))
        raise DatasetValidationError(f"reviewed COCO frame mismatch; missing={missing}, extra={extra}")
    category_by_id: dict[int, str] = {}
    for item in coco.get("categories", []):
        category_id = int(item["id"])
        if category_id in category_by_id:
            raise DatasetValidationError(f"duplicate COCO category id: {category_id}")
        category_by_id[category_id] = str(item["name"])
    if set(category_by_id.values()) != set(CLASS_NAMES):
        raise DatasetValidationError(f"reviewed categories must be exactly {CLASS_NAMES}")
    if len(category_by_id) != len(CLASS_NAMES):
        raise DatasetValidationError("reviewed categories contain duplicate class names")
    image_id_to_source = {int(image["id"]): source for source, image in images_by_source.items()}
    rows_by_source: dict[str, list[str]] = defaultdict(list)
    annotations_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    normalized_annotations: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    annotation_ids: set[int] = set()
    for annotation in coco.get("annotations", []):
        annotation_id = int(annotation["id"])
        if annotation_id in annotation_ids:
            raise DatasetValidationError(f"duplicate COCO annotation id: {annotation_id}")
        annotation_ids.add(annotation_id)
        source = image_id_to_source.get(int(annotation["image_id"]))
        if source is None:
            raise DatasetValidationError(f"annotation {annotation.get('id')} references an unknown image")
        name = category_by_id.get(int(annotation["category_id"]))
        if name not in CLASS_NAMES:
            raise DatasetValidationError(f"annotation {annotation.get('id')} has an unknown category")
        frame = frames[source]
        annotations_by_source[source].append(annotation)
        distance = annotation.get("distance_m")
        if distance is not None:
            try:
                distance_value = float(distance)
            except (TypeError, ValueError) as error:
                raise DatasetValidationError(f"annotation {annotation_id} has invalid distance_m") from error
            if not math.isfinite(distance_value) or distance_value < 0.0:
                raise DatasetValidationError(f"annotation {annotation_id} has invalid distance_m")
        polygons = _validated_polygons(annotation, int(frame["width"]), int(frame["height"]))
        rows_by_source[source].extend(
            _polygon_rows(polygons, int(frame["width"]), int(frame["height"]), CLASS_NAMES.index(name))
        )
        normalized_annotations.append(_normalized_annotation(annotation, polygons))
        class_counts[name] += 1
    try:
        reviewed_coco_digest = canonical_sha256(coco)
    except (TypeError, ValueError) as error:
        raise DatasetValidationError("reviewed COCO cannot be canonically hashed") from error
    if signoff.get("reviewed_coco_canonical_sha256") != reviewed_coco_digest:
        raise DatasetValidationError("review signoff is not bound to this exact reviewed COCO")
    split_counts: Counter[str] = Counter()
    empty_counts: Counter[str] = Counter()
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for source, frame in frames.items():
        approval = signoffs.get(source, {})
        if approval.get("status") != "approved" or not str(approval.get("reviewer", "")).strip():
            raise DatasetValidationError(f"frame {source} is not explicitly approved by a reviewer")
        reviewed_utc = str(approval.get("reviewed_utc", "")).strip()
        try:
            reviewed_at = datetime.fromisoformat(reviewed_utc.replace("Z", "+00:00"))
        except ValueError as error:
            raise DatasetValidationError(f"frame {source} has no valid reviewed_utc timestamp") from error
        if reviewed_at.tzinfo is None:
            raise DatasetValidationError(f"frame {source} reviewed_utc must include a timezone")
        frame_annotations = annotations_by_source[source]
        if approval.get("annotation_count") != len(frame_annotations):
            raise DatasetValidationError(f"frame {source} annotation_count does not match reviewed COCO")
        if approval.get("annotations_sha256") != annotation_review_digest(frame_annotations):
            raise DatasetValidationError(f"frame {source} annotation hash changed after human signoff")
        if not frame_annotations and approval.get("empty_confirmed") is not True:
            raise DatasetValidationError(f"empty frame {source} lacks explicit empty_confirmed=true")
        image_path = (root / frame["image"]).resolve()
        try:
            image_path.relative_to(root.resolve())
        except ValueError as error:
            raise DatasetValidationError(f"frame {source} image path escapes the capture root") from error
        if not image_path.is_file() or sha256_file(image_path) != frame["sha256"]:
            raise DatasetValidationError(f"frame {source} is missing or its SHA-256 changed")
        split = group_splits[frame["capture_group"]]
        hash_splits[frame["sha256"]].add(split)
        split_counts[split] += 1
        empty_counts[split] += int(not rows_by_source[source])
    leaked_hashes = sorted(digest for digest, splits in hash_splits.items() if len(splits) > 1)
    if leaked_hashes:
        raise DatasetValidationError(f"identical image hashes cross splits: {leaked_hashes}")
    return {
        "frames": frames,
        "rows_by_source": rows_by_source,
        "annotations_by_source": annotations_by_source,
        "normalized_coco": {**coco, "annotations": normalized_annotations},
        "split_counts": split_counts,
        "empty_counts": empty_counts,
        "class_counts": class_counts,
    }


def build_split_coco(
    coco: dict[str, Any],
    frames: dict[str, dict[str, Any]],
    group_splits: dict[str, str],
    split: str,
    fingerprint: str,
) -> dict[str, Any]:
    selected_images: list[dict[str, Any]] = []
    selected_numeric_ids: set[int] = set()
    for image in coco.get("images", []):
        source = str(image["source_image_id"])
        frame = frames[source]
        if group_splits[frame["capture_group"]] != split:
            continue
        selected_numeric_ids.add(int(image["id"]))
        selected_images.append(
            {
                **image,
                "source_image_id": source,
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": frame["capture_group"],
                "sha256": frame["sha256"],
                "split": split,
            }
        )
    return {
        "info": {
            "description": f"Human-reviewed sealed target-vehicle {split} ground truth",
            "ground_truth": True,
            "split": split,
            "capture_dataset_fingerprint_sha256": fingerprint,
            "policy": (
                "Validation truth may be used for model/threshold selection. Test truth must remain sealed "
                "until weights and thresholds are frozen."
            ),
        },
        "categories": coco.get("categories", []),
        "images": selected_images,
        "annotations": [
            annotation for annotation in coco.get("annotations", [])
            if int(annotation["image_id"]) in selected_numeric_ids
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish human-approved target-vehicle COCO polygons as a frozen YOLO dataset")
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--reviewed-coco", required=True)
    parser.add_argument("--review-signoff", required=True)
    parser.add_argument("--group-splits", required=True, help="JSON object mapping capture_group to train/val/test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    capture_path = Path(args.capture_manifest).resolve()
    root = capture_path.parent
    coco_path = Path(args.reviewed_coco).resolve()
    signoff_path = Path(args.review_signoff).resolve()
    split_path = Path(args.group_splits).resolve()
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    signoff = json.loads(signoff_path.read_text(encoding="utf-8"))
    group_splits = json.loads(split_path.read_text(encoding="utf-8"))
    checked = validate_release_inputs(capture, coco, signoff, group_splits, root)
    output = Path(args.output).resolve()
    lock_path = output / "dataset_lock.json"
    if lock_path.exists():
        raise SystemExit(f"Refusing to overwrite frozen dataset: {lock_path}")
    output.mkdir(parents=True, exist_ok=True)
    artifact_hashes: dict[str, str] = {}
    test_frames: list[dict[str, Any]] = []
    for source, frame in checked["frames"].items():
        split = group_splits[frame["capture_group"]]
        image_source = (root / frame["image"]).resolve()
        image_destination = output / "images" / split / f"{source}{image_source.suffix.lower()}"
        label_destination = output / "labels" / split / f"{source}.txt"
        image_destination.parent.mkdir(parents=True, exist_ok=True)
        label_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_source, image_destination)
        label_destination.write_text("\n".join(checked["rows_by_source"][source]) + ("\n" if checked["rows_by_source"][source] else ""), encoding="utf-8")
        artifact_hashes[image_destination.relative_to(output).as_posix()] = sha256_file(image_destination)
        artifact_hashes[label_destination.relative_to(output).as_posix()] = sha256_file(label_destination)
        if split == "test":
            test_frames.append({"image_id": source, "capture_group": frame["capture_group"], "image_sha256": frame["sha256"]})
    yaml_lines = ["path: .", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    (output / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    frozen_test = {
        "schema": "sanitation-frozen-test/1",
        "dataset_fingerprint_sha256": capture["dataset_fingerprint_sha256"],
        "groups": sorted({row["capture_group"] for row in test_frames}),
        "frames": test_frames,
        "policy": "Never use these images or annotations for training, model selection, threshold selection, preannotation iteration or active learning.",
    }
    frozen_test_path = output / "frozen_test.json"
    frozen_test_path.write_text(json.dumps(frozen_test, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact_hashes[frozen_test_path.relative_to(output).as_posix()] = sha256_file(frozen_test_path)
    for split in ("val", "test"):
        split_truth = build_split_coco(
            checked["normalized_coco"],
            checked["frames"],
            group_splits,
            split,
            capture["dataset_fingerprint_sha256"],
        )
        split_truth_path = output / f"ground_truth_{split}.json"
        split_truth_path.write_text(json.dumps(split_truth, ensure_ascii=False, indent=2), encoding="utf-8")
        artifact_hashes[split_truth_path.relative_to(output).as_posix()] = sha256_file(split_truth_path)
    lock = {
        "schema": DATASET_RELEASE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(CLASS_NAMES),
        "capture_dataset_fingerprint_sha256": capture["dataset_fingerprint_sha256"],
        "review_signoff_schema": REVIEW_SIGNOFF_SCHEMA,
        "reviewed_coco_canonical_sha256": canonical_sha256(coco),
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path), "reviewed_coco": sha256_file(coco_path),
            "review_signoff": sha256_file(signoff_path), "group_splits": sha256_file(split_path),
        },
        "split_counts": dict(checked["split_counts"]),
        "empty_image_counts": dict(checked["empty_counts"]),
        "class_instance_counts": dict(checked["class_counts"]),
        "artifact_hashes": artifact_hashes,
        "review_policy": (
            "Every frame is explicitly approved by a named reviewer and timestamp. Each signoff is bound to "
            "the exact final per-frame annotations; zero-annotation frames require empty_confirmed=true. "
            "Every annotation has a finite, in-bounds, non-degenerate, non-self-intersecting polygon."
        ),
    }
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in lock.items() if key != "artifact_hashes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
