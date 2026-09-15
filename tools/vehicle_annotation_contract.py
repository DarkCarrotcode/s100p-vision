from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable


CATEGORIES = {
    "litter": 1,
    "leaf": 2,
    "static_obstacle": 3,
    "dynamic_obstacle": 4,
}


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_frame_splits(
    manifest: dict[str, Any],
    group_splits: dict[str, str] | None,
) -> dict[str, str]:
    valid = {"train", "val", "test", "unassigned"}
    if group_splits is not None:
        groups = {str(frame["capture_group"]) for frame in manifest.get("frames", [])}
        missing = sorted(groups - set(group_splits))
        extra = sorted(set(group_splits) - groups)
        if missing:
            raise ValueError(
                f"capture groups have no split assignment: {missing}; extra={extra}"
            )
        if extra:
            raise ValueError(f"group split contains unknown capture groups: {extra}")
        if any(value not in {"train", "val", "test"} for value in group_splits.values()):
            raise ValueError("group split values must be train, val or test")
    resolved: dict[str, str] = {}
    for frame in manifest.get("frames", []):
        source = str(frame["image_id"])
        if source in resolved:
            raise ValueError(f"duplicate capture image_id: {source}")
        split = (
            group_splits[str(frame["capture_group"])]
            if group_splits is not None
            else str(frame.get("split", "unassigned"))
        )
        if split not in valid:
            raise ValueError(f"invalid frame split: {split}")
        resolved[source] = split
    return resolved


def validate_manifest_images(
    manifest: dict[str, Any],
    capture_root: Path,
    frame_splits: dict[str, str],
    *,
    include_splits: Iterable[str],
) -> dict[str, Path]:
    """Resolve and hash-check a selected frozen partition without opening images."""
    allowed = set(include_splits)
    root = capture_root.resolve()
    verified: dict[str, Path] = {}
    for frame in manifest.get("frames", []):
        source = str(frame["image_id"])
        split = frame_splits[source]
        if split not in allowed:
            continue
        image_path = (root / str(frame["image"])).resolve()
        try:
            image_path.relative_to(root)
        except ValueError as error:
            raise ValueError(f"manifest image path escapes capture root: {image_path}") from error
        if not image_path.is_file():
            raise ValueError(f"manifest image is missing: {image_path}")
        expected = str(frame["sha256"]).lower()
        actual = sha256_file(image_path)
        if actual != expected:
            raise ValueError(
                f"manifest image hash changed: {image_path}; expected={expected}, actual={actual}"
            )
        verified[source] = image_path
    return verified


def blind_test_coco(
    manifest: dict[str, Any],
    frame_splits: dict[str, str],
) -> dict[str, Any]:
    """Build a test annotation package without running or embedding model output."""
    images: list[dict[str, Any]] = []
    for frame in manifest.get("frames", []):
        source = str(frame["image_id"])
        if frame_splits[source] != "test":
            continue
        images.append(
            {
                "id": len(images) + 1,
                "file_name": str(frame["image"]),
                "width": int(frame["width"]),
                "height": int(frame["height"]),
                "capture_group": str(frame["capture_group"]),
                "split": "test",
                "source_image_id": source,
                "sha256": str(frame["sha256"]),
                "timestamp_s": float(frame["timestamp_s"]),
                "review_status": "blind_annotation_pending",
            }
        )
    return {
        "info": {
            "description": (
                "BLIND target-vehicle test annotation package; no model inference or "
                "prelabel was run on these frames"
            ),
            "version": "1",
            "capture_dataset_fingerprint_sha256": manifest.get(
                "dataset_fingerprint_sha256"
            ),
            "model_inference_run": False,
            "model_output_embedded": False,
            "ground_truth": False,
            "policy": (
                "Annotate manually in an isolated task. Never use these images or labels "
                "for training, active learning, checkpoint selection or threshold selection."
            ),
        },
        "licenses": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "sanitation"}
            for name, category_id in CATEGORIES.items()
        ],
        "images": images,
        "annotations": [],
    }
