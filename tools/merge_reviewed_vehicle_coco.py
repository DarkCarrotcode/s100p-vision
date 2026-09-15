from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from tools.vehicle_annotation_contract import CATEGORIES, sha256_file


class ReviewedCocoMergeError(ValueError):
    pass


def _category_names(coco: dict[str, Any], package_name: str) -> dict[int, str]:
    result: dict[int, str] = {}
    for row in coco.get("categories", []):
        category_id = int(row["id"])
        if category_id in result:
            raise ReviewedCocoMergeError(
                f"{package_name} has duplicate category id {category_id}"
            )
        result[category_id] = str(row["name"])
    if set(result.values()) != set(CATEGORIES):
        raise ReviewedCocoMergeError(
            f"{package_name} categories must be exactly {tuple(CATEGORIES)}"
        )
    if len(result) != len(CATEGORIES):
        raise ReviewedCocoMergeError(f"{package_name} has duplicate category names")
    return result


def _indexed_images(
    coco: dict[str, Any], package_name: str
) -> tuple[dict[str, dict[str, Any]], dict[int, str]]:
    by_source: dict[str, dict[str, Any]] = {}
    numeric_to_source: dict[int, str] = {}
    for row in coco.get("images", []):
        numeric_id = int(row["id"])
        source = str(row.get("source_image_id", ""))
        if not source:
            raise ReviewedCocoMergeError(
                f"{package_name} image {numeric_id} lacks source_image_id"
            )
        if numeric_id in numeric_to_source:
            raise ReviewedCocoMergeError(
                f"{package_name} has duplicate numeric image id {numeric_id}"
            )
        if source in by_source:
            raise ReviewedCocoMergeError(
                f"{package_name} has duplicate source image id {source}"
            )
        numeric_to_source[numeric_id] = source
        by_source[source] = row
    return by_source, numeric_to_source


def _validate_capture_and_splits(
    capture: dict[str, Any], group_splits: dict[str, str]
) -> dict[str, dict[str, Any]]:
    if capture.get("schema") != "sanitation-target-capture/1":
        raise ReviewedCocoMergeError("capture manifest schema must be sanitation-target-capture/1")
    frames: dict[str, dict[str, Any]] = {}
    groups: set[str] = set()
    for frame in capture.get("frames", []):
        source = str(frame["image_id"])
        if source in frames:
            raise ReviewedCocoMergeError(f"duplicate capture image_id: {source}")
        group = str(frame["capture_group"])
        frames[source] = frame
        groups.add(group)
    if not frames:
        raise ReviewedCocoMergeError("capture manifest contains no frames")
    missing = sorted(groups - set(group_splits))
    extra = sorted(set(group_splits) - groups)
    if missing or extra:
        raise ReviewedCocoMergeError(
            f"group split coverage mismatch; missing={missing}, extra={extra}"
        )
    if any(value not in {"train", "val", "test"} for value in group_splits.values()):
        raise ReviewedCocoMergeError("group split values must be train, val or test")
    return frames


def merge_reviewed_coco(
    capture: dict[str, Any],
    group_splits: dict[str, str],
    development_coco: dict[str, Any],
    blind_test_coco: dict[str, Any],
    *,
    development_sha256: str | None = None,
    blind_test_sha256: str | None = None,
) -> dict[str, Any]:
    """Merge reviewed train/val and independently reviewed blind-test COCO files.

    The test package must never carry model confidence or provenance fields. This
    function does not declare ground truth: a later per-frame human signoff still
    binds the exact merged COCO before the dataset finalizer will accept it.
    """
    frames = _validate_capture_and_splits(capture, group_splits)
    dev_expected = {
        source
        for source, frame in frames.items()
        if group_splits[str(frame["capture_group"])] in {"train", "val"}
    }
    test_expected = {
        source
        for source, frame in frames.items()
        if group_splits[str(frame["capture_group"])] == "test"
    }
    if not test_expected:
        raise ReviewedCocoMergeError("at least one frozen test frame is required")

    dev_categories = _category_names(development_coco, "development COCO")
    test_categories = _category_names(blind_test_coco, "blind-test COCO")
    dev_images, dev_numeric_to_source = _indexed_images(
        development_coco, "development COCO"
    )
    test_images, test_numeric_to_source = _indexed_images(
        blind_test_coco, "blind-test COCO"
    )
    if set(dev_images) != dev_expected:
        raise ReviewedCocoMergeError(
            "development COCO image set must exactly equal the train/val partition"
        )
    if set(test_images) != test_expected:
        raise ReviewedCocoMergeError(
            "blind-test COCO image set must exactly equal the test partition"
        )
    if set(dev_images) & set(test_images):
        raise ReviewedCocoMergeError("development and blind-test COCO images overlap")

    merged_images: list[dict[str, Any]] = []
    output_image_id: dict[str, int] = {}
    for source in sorted(frames):
        frame = frames[source]
        split = group_splits[str(frame["capture_group"])]
        package_image = test_images[source] if split == "test" else dev_images[source]
        if str(package_image.get("capture_group", frame["capture_group"])) != str(
            frame["capture_group"]
        ):
            raise ReviewedCocoMergeError(
                f"image {source} capture_group changed in reviewed COCO"
            )
        if int(package_image.get("width", frame["width"])) != int(frame["width"]) or int(
            package_image.get("height", frame["height"])
        ) != int(frame["height"]):
            raise ReviewedCocoMergeError(
                f"image {source} dimensions changed in reviewed COCO"
            )
        numeric_id = len(merged_images) + 1
        output_image_id[source] = numeric_id
        merged_images.append(
            {
                "id": numeric_id,
                "file_name": str(frame["image"]),
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": str(frame["capture_group"]),
                "split": split,
                "source_image_id": source,
                "sha256": str(frame["sha256"]),
                "timestamp_s": float(frame["timestamp_s"]),
                "review_partition": "blind_test" if split == "test" else "development",
            }
        )

    merged_annotations: list[dict[str, Any]] = []
    for package_name, coco, numeric_to_source, category_names, is_test in (
        (
            "development COCO",
            development_coco,
            dev_numeric_to_source,
            dev_categories,
            False,
        ),
        (
            "blind-test COCO",
            blind_test_coco,
            test_numeric_to_source,
            test_categories,
            True,
        ),
    ):
        seen_annotation_ids: set[int] = set()
        for annotation in coco.get("annotations", []):
            old_annotation_id = int(annotation["id"])
            if old_annotation_id in seen_annotation_ids:
                raise ReviewedCocoMergeError(
                    f"{package_name} has duplicate annotation id {old_annotation_id}"
                )
            seen_annotation_ids.add(old_annotation_id)
            source = numeric_to_source.get(int(annotation["image_id"]))
            if source is None:
                raise ReviewedCocoMergeError(
                    f"{package_name} annotation {old_annotation_id} references an unknown image"
                )
            category_name = category_names.get(int(annotation["category_id"]))
            if category_name is None:
                raise ReviewedCocoMergeError(
                    f"{package_name} annotation {old_annotation_id} has an unknown category"
                )
            if is_test:
                prohibited = sorted(
                    key for key in ("score", "source_model") if key in annotation
                )
                review_status = str(annotation.get("review_status", "")).lower()
                if "unreviewed" in review_status or "suggestion" in review_status:
                    prohibited.append("review_status")
                if prohibited:
                    raise ReviewedCocoMergeError(
                        "blind-test annotation contains model/prelabel fields: "
                        + ", ".join(prohibited)
                    )
            normalized = {
                key: value
                for key, value in annotation.items()
                if key not in {"id", "image_id", "category_id"}
            }
            normalized.update(
                {
                    "id": len(merged_annotations) + 1,
                    "image_id": output_image_id[source],
                    "category_id": CATEGORIES[category_name],
                }
            )
            merged_annotations.append(normalized)

    return {
        "info": {
            "description": (
                "Merged reviewed target-vehicle annotations; requires a new exact-COCO "
                "per-frame signoff before dataset finalization"
            ),
            "version": "1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture_dataset_fingerprint_sha256": capture.get(
                "dataset_fingerprint_sha256"
            ),
            "development_reviewed_coco_sha256": development_sha256,
            "blind_test_reviewed_coco_sha256": blind_test_sha256,
            "blind_test_model_output_permitted": False,
            "ground_truth": False,
            "policy": (
                "Test annotations were produced in a separate no-prelabel task. Generate "
                "review_signoff.json from this exact merged file before finalization."
            ),
        },
        "licenses": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "sanitation"}
            for name, category_id in CATEGORIES.items()
        ],
        "images": merged_images,
        "annotations": merged_annotations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge human-reviewed train/val COCO with a separately reviewed no-prelabel "
            "test COCO"
        )
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--reviewed-development-coco", required=True)
    parser.add_argument("--reviewed-blind-test-coco", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    capture_path = Path(args.capture_manifest).resolve()
    splits_path = Path(args.group_splits).resolve()
    development_path = Path(args.reviewed_development_coco).resolve()
    test_path = Path(args.reviewed_blind_test_coco).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite merged reviewed COCO: {output}")
    try:
        payload = merge_reviewed_coco(
            json.loads(capture_path.read_text(encoding="utf-8")),
            json.loads(splits_path.read_text(encoding="utf-8")),
            json.loads(development_path.read_text(encoding="utf-8")),
            json.loads(test_path.read_text(encoding="utf-8")),
            development_sha256=sha256_file(development_path),
            blind_test_sha256=sha256_file(test_path),
        )
    except (ReviewedCocoMergeError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "images": len(payload["images"]),
                "annotations": len(payload["annotations"]),
                "blind_test_images": sum(
                    image["split"] == "test" for image in payload["images"]
                ),
                "ground_truth": False,
                "next": "Generate and complete review_signoff.json for this exact file.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
