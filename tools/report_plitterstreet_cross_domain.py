from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


CANDIDATE_CLASSES = {"Plastic", "Pile", "Face mask"}


def scaled_box_bucket(annotation: dict[str, Any], image: dict[str, Any], image_size: int) -> str:
    scale = image_size / max(float(image["width"]), float(image["height"]))
    maximum_dimension = max(float(annotation["bbox"][2]), float(annotation["bbox"][3])) * scale
    if maximum_dimension < 8:
        return "lt8"
    if maximum_dimension < 16:
        return "8_16"
    if maximum_dimension < 32:
        return "16_32"
    if maximum_dimension < 96:
        return "32_96"
    return "ge96"


def size_report(
    subset: dict[str, Any], annotations_root: Path, split: str, image_size: int,
) -> dict[str, Any]:
    selected_names = {
        str(record["file_name"])
        for record in subset["records"] if record["split"] == split
    }
    dataset = json.loads(
        (annotations_root / f"annotations_{split}.json").read_text(encoding="utf-8")
    )
    categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
    images = {
        int(item["id"]): item for item in dataset["images"]
        if str(item["file_name"]) in selected_names
    }
    buckets: Counter[str] = Counter()
    maximum_dimensions = []
    widths = []
    heights = []
    class_counts: Counter[str] = Counter()
    for annotation in dataset["annotations"]:
        image = images.get(int(annotation["image_id"]))
        category = categories[int(annotation["category_id"])]
        if image is None or category not in CANDIDATE_CLASSES:
            continue
        scale = image_size / max(float(image["width"]), float(image["height"]))
        width = float(annotation["bbox"][2]) * scale
        height = float(annotation["bbox"][3]) * scale
        widths.append(width)
        heights.append(height)
        maximum_dimensions.append(max(width, height))
        buckets[scaled_box_bucket(annotation, image, image_size)] += 1
        class_counts[category] += 1
    ordered_buckets = {name: buckets[name] for name in ("lt8", "8_16", "16_32", "32_96", "ge96")}
    small_count = ordered_buckets["lt8"] + ordered_buckets["8_16"]
    return {
        "images": len(selected_names),
        "instances": len(maximum_dimensions),
        "category_counts": dict(sorted(class_counts.items())),
        "median_scaled_bbox_width_px": statistics.median(widths),
        "median_scaled_bbox_height_px": statistics.median(heights),
        "median_scaled_bbox_max_dimension_px": statistics.median(maximum_dimensions),
        "max_dimension_bins_px": ordered_buckets,
        "fraction_below_16_px_max_dimension": small_count / len(maximum_dimensions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize immutable pLitterStreet cross-domain runs")
    parser.add_argument("--subset-report", required=True, type=Path)
    parser.add_argument("--annotations-root", required=True, type=Path)
    parser.add_argument("--run", required=True, action="append", help="name=threshold_report.json")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    subset_path = args.subset_report.resolve()
    subset_payload = subset_path.read_bytes()
    subset = json.loads(subset_payload)
    subset_hash = hashlib.sha256(subset_payload).hexdigest()
    runs = []
    for specification in args.run:
        name, separator, raw_path = specification.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError("--run must use name=path")
        path = Path(raw_path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("dataset_report_sha256") != subset_hash:
            raise ValueError(f"dataset report hash mismatch in {path}")
        runs.append({
            "name": name,
            "report": str(path),
            "model": payload["model"],
            "model_sha256": payload["model_sha256"],
            "prediction_label_filter": payload.get("prediction_label_filter"),
            "selected_confidence": payload["selected_confidence"],
            "selection_rule": payload["selection_rule"],
            "validation": payload["validation"],
            "test": payload["test"],
        })
    validation_ranking = [
        item["name"] for item in sorted(
            runs, key=lambda item: item["validation"]["f1"], reverse=True
        )
    ]
    payload = {
        "schema": "plitterstreet-cross-domain-comparison/1",
        "subset_report": str(subset_path),
        "subset_report_sha256": subset_hash,
        "selection_protocol": (
            "Each model selects confidence using only the grouped validation split. Test is then "
            "opened once as a public-domain diagnostic. Because all test results are now observed, "
            "this test subset must not be reused to tune or choose a later model."
        ),
        "image_size": args.image_size,
        "runs": runs,
        "validation_f1_ranking": validation_ranking,
        "validation_selected_model": validation_ranking[0],
        "acceptance": {
            "target_precision": 0.95,
            "target_recall": 0.95,
            "target_f1": 0.95,
            "any_validation_run_meets_target": any(
                all(run["validation"][key] >= 0.95 for key in ("precision", "recall", "f1"))
                for run in runs
            ),
            "any_test_run_meets_target": any(
                all(run["test"][key] >= 0.95 for key in ("precision", "recall", "f1"))
                for run in runs
            ),
        },
        "target_size_distribution": {
            split: size_report(subset, args.annotations_root, split, args.image_size)
            for split in ("val", "test")
        },
        "conclusion": (
            "No evaluated public checkpoint is deployable in this independent pLitterStreet domain. "
            "The validation-selected model is only an initialization candidate; full grouped images, "
            "semantic filtering, retraining and a new untouched evaluation set are required."
        ),
    }
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite comparison report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
