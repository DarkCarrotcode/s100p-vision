from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image


def mask_to_segments(
    mask: np.ndarray,
    leaf_id: int = 5,
    minimum_area: float = 400.0,
    simplify_pixels: float = 1.5,
) -> list[np.ndarray]:
    if mask.ndim != 2:
        raise ValueError("GOOSE label-id mask must be two-dimensional")
    binary = (mask == leaf_id).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: list[np.ndarray] = []
    for contour in contours:
        if cv2.contourArea(contour) < minimum_area:
            continue
        simplified = cv2.approxPolyDP(contour, simplify_pixels, closed=True).reshape(-1, 2)
        if len(simplified) >= 3:
            segments.append(simplified.astype(np.float64))
    return sorted(segments, key=lambda points: -abs(cv2.contourArea(points.astype(np.float32))))


def pairs_below(
    root: Path,
    excluded_sequences: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[Path, Path]]:
    report_path = root / "subset_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        records = report.get("records")
        if not isinstance(records, list) or int(report.get("selected_count", -1)) != len(records):
            raise ValueError(f"subset report membership/count is invalid: {report_path}")
        pairs = []
        seen: set[str] = set()
        for row in records:
            if not isinstance(row, dict):
                raise ValueError(f"subset report record is invalid: {report_path}")
            sequence = str(row.get("sequence", ""))
            stem = str(row.get("stem", ""))
            key = f"{sequence}/{stem}"
            if not sequence or not stem or key in seen:
                raise ValueError(f"subset report has an invalid/duplicate member: {key}")
            seen.add(key)
            if sequence in excluded_sequences:
                continue
            image_path = root / "images" / sequence / f"{stem}.png"
            mask_path = root / "labels" / sequence / f"{stem}.png"
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"subset report member is missing: {key}")
            pairs.append((image_path, mask_path))
        return pairs
    pairs = []
    for image_path in sorted((root / "images").rglob("*.png")):
        if image_path.parent.name in excluded_sequences:
            continue
        mask_path = root / "labels" / image_path.relative_to(root / "images")
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def convert_split(
    roots: list[Path],
    output: Path,
    split: str,
    leaf_id: int,
    minimum_area: float,
    simplify_pixels: float,
    excluded_sequences: set[str] | frozenset[str] = frozenset(),
) -> dict:
    image_output = output / "images" / split
    label_output = output / "labels" / split
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    image_count = 0
    instance_count = 0
    empty_count = 0
    records = []
    for root_index, root in enumerate(roots):
        for image_path, mask_path in pairs_below(root, excluded_sequences):
            relative = image_path.relative_to(root / "images").as_posix()
            token = hashlib.sha256(f"{root_index}:{relative}".encode("utf-8")).hexdigest()[:12]
            stem = f"goose_{root_index}_{token}"
            destination_image = image_output / f"{stem}{image_path.suffix.lower()}"
            destination_label = label_output / f"{stem}.txt"
            shutil.copy2(image_path, destination_image)
            mask = np.asarray(Image.open(mask_path))
            segments = mask_to_segments(mask, leaf_id, minimum_area, simplify_pixels)
            height, width = mask.shape
            lines = []
            for segment in segments:
                normalized = segment / np.asarray([width, height], dtype=np.float64)
                normalized = np.clip(normalized, 0.0, 1.0)
                coordinates = " ".join(f"{value:.8f}" for value in normalized.reshape(-1))
                lines.append(f"0 {coordinates}")
            destination_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            image_count += 1
            instance_count += len(lines)
            empty_count += int(not lines)
            records.append({
                "source_image": str(image_path),
                "source_mask": str(mask_path),
                "image": str(destination_image),
                "label": str(destination_label),
                "instances": len(lines),
            })
    return {
        "images": image_count,
        "instances": instance_count,
        "empty_images": empty_count,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GOOSE leaf masks to one-class YOLO segments")
    parser.add_argument("--train-root", action="append", required=True)
    parser.add_argument("--val-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--leaf-id", type=int, default=5)
    parser.add_argument("--minimum-area", type=float, default=400.0)
    parser.add_argument("--simplify-pixels", type=float, default=1.5)
    parser.add_argument(
        "--exclude-train-sequence",
        action="append",
        default=[],
        help="Sequence directory excluded from training; repeat to prevent validation capture leakage",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve()
    train = convert_split(
        [Path(value).resolve() for value in args.train_root],
        output,
        "train",
        args.leaf_id,
        args.minimum_area,
        args.simplify_pixels,
        set(args.exclude_train_sequence),
    )
    validation = convert_split(
        [Path(value).resolve() for value in args.val_root],
        output,
        "val",
        args.leaf_id,
        args.minimum_area,
        args.simplify_pixels,
    )
    dataset_yaml = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: leaf\n"
    )
    (output / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    report = {
        "source": "GOOSE semantic label-id masks",
        "leaf_id": args.leaf_id,
        "minimum_contour_area_pixels": args.minimum_area,
        "simplify_pixels": args.simplify_pixels,
        "excluded_train_sequences": sorted(set(args.exclude_train_sequence)),
        "train": train,
        "validation": validation,
        "warning": (
            "Semantic leaf regions become connected-component polygons, not individual leaves. "
            "Validation remains public off-road data and is not a target-sweeper acceptance set."
        ),
    }
    (output / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "leaf_id": args.leaf_id,
        "train": {key: value for key, value in train.items() if key != "records"},
        "validation": {key: value for key, value in validation.items() if key != "records"},
        "warning": report["warning"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
