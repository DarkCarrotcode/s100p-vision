from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from tools.prepare_goose_leaf_yolo import pairs_below


STATIC_OBSTACLE_IDS = frozenset({
    1,   # traffic_cone
    4,   # generic obstacle
    6,   # street_light
    10,  # road_block
    17,  # bush
    22,  # curb
    25,  # boom_barrier
    28,  # tree_trunk
    38,  # building
    39,  # wall
    40,  # rock
    41,  # fence
    42,  # guard_rail
    45,  # pole
    46,  # traffic_sign
    47,  # misc_sign
    48,  # barrier_tape
    51,  # high_grass
    57,  # heavy_machinery
    58,  # container
    59,  # hedge
    60,  # barrel
    61,  # pipe
    62,  # tree_root
})

DYNAMIC_OBSTACLE_IDS = frozenset({
    12, 13, 14, 15, 20, 32, 33, 34, 35, 36, 37, 49, 63,
})


def group_segments(
    mask: np.ndarray,
    label_ids: frozenset[int],
    minimum_area: float = 100.0,
    simplify_pixels: float = 1.5,
) -> list[np.ndarray]:
    if mask.ndim != 2:
        raise ValueError("GOOSE label-id mask must be two-dimensional")
    binary = np.isin(mask, tuple(label_ids)).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for contour in contours:
        if cv2.contourArea(contour) < minimum_area:
            continue
        simplified = cv2.approxPolyDP(contour, simplify_pixels, closed=True).reshape(-1, 2)
        if len(simplified) >= 3:
            segments.append(simplified.astype(np.float64))
    return sorted(segments, key=lambda points: -abs(cv2.contourArea(points.astype(np.float32))))


def convert_split(
    roots: list[Path],
    output: Path,
    split: str,
    excluded_sequences: set[str],
    minimum_area: float,
    simplify_pixels: float,
) -> dict:
    image_output = output / "images" / split
    label_output = output / "labels" / split
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    records = []
    class_instances = {"static_obstacle": 0, "dynamic_obstacle": 0}
    class_frames = {"static_obstacle": 0, "dynamic_obstacle": 0}
    empty_images = 0
    for root_index, root in enumerate(roots):
        for image_path, mask_path in pairs_below(root, excluded_sequences):
            relative = image_path.relative_to(root / "images").as_posix()
            token = hashlib.sha256(f"{root_index}:{relative}".encode("utf-8")).hexdigest()[:12]
            stem = f"goose_obstacle_{root_index}_{token}"
            destination_image = image_output / f"{stem}{image_path.suffix.lower()}"
            destination_label = label_output / f"{stem}.txt"
            shutil.copy2(image_path, destination_image)
            mask = np.asarray(Image.open(mask_path))
            height, width = mask.shape
            grouped = [
                group_segments(mask, STATIC_OBSTACLE_IDS, minimum_area, simplify_pixels),
                group_segments(mask, DYNAMIC_OBSTACLE_IDS, minimum_area, simplify_pixels),
            ]
            lines = []
            per_class = {}
            for class_id, (name, segments) in enumerate(zip(class_instances, grouped)):
                per_class[name] = len(segments)
                class_instances[name] += len(segments)
                class_frames[name] += int(bool(segments))
                for segment in segments:
                    normalized = np.clip(
                        segment / np.asarray([width, height], dtype=np.float64), 0.0, 1.0
                    )
                    lines.append(
                        f"{class_id} " + " ".join(f"{value:.8f}" for value in normalized.reshape(-1))
                    )
            destination_label.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            empty_images += int(not lines)
            records.append({
                "sequence": image_path.parent.name,
                "source_image": str(image_path),
                "source_mask": str(mask_path),
                "image": str(destination_image),
                "label": str(destination_label),
                "instances": per_class,
            })
    return {
        "images": len(records),
        "empty_images": empty_images,
        "class_instances": class_instances,
        "class_frames": class_frames,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GOOSE masks to static/dynamic obstacle YOLO segments")
    parser.add_argument("--train-root", action="append", required=True)
    parser.add_argument("--val-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude-train-sequence", action="append", default=[])
    parser.add_argument("--minimum-area", type=float, default=100.0)
    parser.add_argument("--simplify-pixels", type=float, default=1.5)
    args = parser.parse_args()
    if args.minimum_area <= 0 or args.simplify_pixels < 0:
        raise SystemExit("minimum-area must be positive and simplify-pixels non-negative")

    output = Path(args.output).resolve()
    excluded = set(args.exclude_train_sequence)
    train = convert_split(
        [Path(value).resolve() for value in args.train_root], output, "train",
        excluded, args.minimum_area, args.simplify_pixels,
    )
    validation = convert_split(
        [Path(value).resolve() for value in args.val_root], output, "val",
        set(), args.minimum_area, args.simplify_pixels,
    )
    (output / "dataset.yaml").write_text(
        f"path: {output.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: static_obstacle\n  1: dynamic_obstacle\n",
        encoding="utf-8",
    )
    report = {
        "source": "GOOSE semantic label-id masks, CC BY-SA 4.0",
        "static_obstacle_label_ids": sorted(STATIC_OBSTACLE_IDS),
        "dynamic_obstacle_label_ids": sorted(DYNAMIC_OBSTACLE_IDS),
        "excluded_train_sequences": sorted(excluded),
        "minimum_contour_area_pixels": args.minimum_area,
        "simplify_pixels": args.simplify_pixels,
        "train": train,
        "validation": validation,
        "warning": (
            "Labels are action-oriented obstacle groups for local mapping, not the original 64-class "
            "taxonomy. Camera-domain and safety validation on the target sweeper remain mandatory."
        ),
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "train": {key: value for key, value in train.items() if key != "records"},
        "validation": {key: value for key, value in validation.items() if key != "records"},
        "excluded_train_sequences": sorted(excluded),
        "warning": report["warning"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
