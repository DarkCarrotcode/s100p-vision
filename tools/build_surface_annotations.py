from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.prepare_vehicle_video import sha256_file
from tools.select_surface_threshold import ANNOTATION_SCHEMA


def build_annotations(
    capture_path: Path,
    split_path: Path,
    mask_dir: Path,
    output_path: Path,
    *,
    split: str,
    reviewer: str,
    reviewed_utc: str,
) -> dict:
    capture_path = capture_path.resolve()
    split_path = split_path.resolve()
    mask_dir = mask_dir.resolve()
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite surface annotations: {output_path}")
    if split not in {"val", "test"}:
        raise ValueError("surface annotation split must be val or test")
    if not reviewer.strip():
        raise ValueError("surface annotations require a named reviewer")
    parsed_review = datetime.fromisoformat(reviewed_utc.replace("Z", "+00:00"))
    if parsed_review.tzinfo is None:
        raise ValueError("surface reviewed_utc must include a timezone")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    fingerprint = capture.get("dataset_fingerprint_sha256")
    if (
        capture.get("schema") != "sanitation-target-capture/1"
        or not isinstance(fingerprint, str) or len(fingerprint) != 64
    ):
        raise ValueError("capture manifest schema/fingerprint is invalid")
    frame_rows = capture.get("frames")
    if not isinstance(frame_rows, list):
        raise ValueError("capture frames must be a list")
    frame_ids = [str(frame.get("image_id", "")) for frame in frame_rows]
    if any(not image_id for image_id in frame_ids) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("capture image_id values must be nonempty and unique")
    frames = dict(zip(frame_ids, frame_rows))
    capture_groups = {str(frame.get("capture_group")) for frame in frame_rows}
    missing_groups = sorted(capture_groups - set(splits))
    if missing_groups:
        raise ValueError(f"capture groups have no split assignment: {missing_groups}")
    if any(value not in {"train", "val", "test"} for value in splits.values()):
        raise ValueError("group split values must be train, val or test")
    selected = {
        image_id: frame for image_id, frame in frames.items()
        if splits.get(str(frame.get("capture_group"))) == split
    }
    if not selected:
        raise ValueError(f"capture has no {split} frames")
    if any(
        not image_id or Path(image_id).name != image_id
        for image_id in selected
    ):
        raise ValueError("image_id must be a safe filename stem for surface masks")
    expected_names = {f"{image_id}.png" for image_id in selected}
    actual_names = {path.name for path in mask_dir.glob("*.png")}
    if actual_names != expected_names:
        raise ValueError(
            "surface mask directory must contain exactly the selected split: "
            f"missing={sorted(expected_names - actual_names)}, "
            f"extra={sorted(actual_names - expected_names)}"
        )
    try:
        mask_dir.relative_to(output_path.parent)
    except ValueError as error:
        raise ValueError(
            "surface mask directory must be inside the annotation manifest directory"
        ) from error
    rows = []
    for image_id in sorted(selected):
        frame = selected[image_id]
        mask = mask_dir / f"{image_id}.png"
        with Image.open(mask) as handle:
            expected_size = (int(frame["width"]), int(frame["height"]))
            if handle.mode not in {"1", "L"} or handle.size != expected_size:
                raise ValueError(f"surface mask mode/size is invalid: {image_id}")
            values = np.asarray(handle.convert("L"), dtype=np.uint8)
        if not np.all(np.isin(np.unique(values), (0, 255))):
            raise ValueError(f"surface mask must contain only 0/255: {image_id}")
        rows.append({
            "image_id": image_id,
            "capture_group": str(frame["capture_group"]),
            "image_sha256": str(frame["sha256"]),
            "mask": mask.relative_to(output_path.parent).as_posix(),
            "mask_sha256": sha256_file(mask),
            "width": expected_size[0],
            "height": expected_size[1],
            "traversable_pixels": int(np.count_nonzero(values)),
            "pixels": int(values.size),
        })
    report = {
        "schema": ANNOTATION_SCHEMA,
        "evidence_scope": "target_vehicle",
        "split": split,
        "capture_dataset_fingerprint_sha256": fingerprint,
        "reviewer": reviewer.strip(),
        "reviewed_utc": reviewed_utc,
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path),
            "group_splits": sha256_file(split_path),
        },
        "frames": rows,
        "policy": (
            "Every mask was reviewed at source resolution. Val and test manifests are "
            "built separately; test annotations must never be passed to threshold selection."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a reviewed, hash-bound target-vehicle surface annotation manifest"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reviewed-utc", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = build_annotations(
        Path(args.capture_manifest), Path(args.group_splits), Path(args.mask_dir),
        Path(args.output), split=args.split, reviewer=args.reviewer,
        reviewed_utc=args.reviewed_utc,
    )
    output = Path(args.output).resolve()
    print(json.dumps({
        "output": str(output),
        "output_sha256": sha256_file(output),
        "split": report["split"],
        "frames": len(report["frames"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
