from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_components(mask: np.ndarray) -> int:
    return int(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1)


def audit(conversion_path: Path, split: str) -> dict:
    conversion_path = conversion_path.resolve()
    conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
    if conversion.get("schema") != "lost-and-found-yolo-conversion/1":
        raise ValueError("conversion schema mismatch")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    records = conversion["splits"][split]["records"]
    x0, y0, x1, y1 = map(int, conversion["crop_xyxy"])
    width, height = map(int, conversion["output_size_wh"])
    rows = []
    source_total = 0
    resized_total = 0
    for record in records:
        source = Path(record["source_mask"])
        mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"cannot decode source mask: {source}")
        cropped = (mask[y0:y1, x0:x1] == 2).astype(np.uint8)
        source_count = count_components(cropped)
        resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_NEAREST)
        resized_count = count_components(resized)
        if source_count != int(record["instances"]):
            raise ValueError(f"source component count differs from conversion record: {source}")
        source_total += source_count
        resized_total += resized_count
        if source_count != resized_count:
            rows.append({
                "source_mask": str(source.resolve()),
                "source_mask_sha256": record["source_mask_sha256"],
                "converted_image": record["image"],
                "source_crop_components": source_count,
                "resized_raster_components": resized_count,
                "delta": resized_count - source_count,
            })
    return {
        "schema": "lost-and-found-resized-component-audit/1",
        "conversion_report": str(conversion_path),
        "conversion_report_sha256": sha256(conversion_path),
        "split": split,
        "images": len(records),
        "crop_xyxy": [x0, y0, x1, y1],
        "output_size_wh": [width, height],
        "source_crop_components": source_total,
        "resized_raster_components": resized_total,
        "delta": resized_total - source_total,
        "differing_images": len(rows),
        "differences": rows,
        "interpretation": (
            "Conversion instances count source-crop connected regions before polygon simplification; "
            "evaluation components count the nearest-neighbor resized binary truth raster. Sampling may "
            "split or merge thin connections. Pixel metrics always use the resized binary truth raster."
        ),
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit component topology after LostAndFound truth-mask resize")
    parser.add_argument("--conversion", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("train", "val", "test"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.conversion, args.split)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "split", "images", "source_crop_components", "resized_raster_components",
        "delta", "differing_images",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
