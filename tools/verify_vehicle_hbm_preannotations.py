from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from tools.preannotate_vehicle_hbm import (
    INFERENCE_RECORD_SCHEMA,
    PRELABEL_SCHEMA,
    SUMMARY_SCHEMA,
    parse_model_specs,
)
from tools.vehicle_annotation_contract import CATEGORIES, resolve_frame_splits, sha256_file


VERIFICATION_SCHEMA = "cleaner.vision-hbm-preannotation-verification/1.0"
OUTPUT_FILES = {
    "prelabels_coco.json",
    "blind_test_annotation_coco.json",
    "inference_records.jsonl",
    "review_queue.csv",
    "summary.json",
}


def verify_hbm_preannotation_outputs(
    manifest: dict[str, Any],
    frame_splits: dict[str, str],
    model_config: dict[str, Any],
    config_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if manifest.get("schema") != "sanitation-target-capture/1":
        raise ValueError("unsupported capture manifest schema")
    if not output_dir.is_dir():
        raise ValueError("HBM preannotation output directory is missing")
    actual_files = {path.name for path in output_dir.iterdir() if path.is_file()}
    if actual_files != OUTPUT_FILES:
        raise ValueError(
            f"HBM preannotation output file set differs; missing={sorted(OUTPUT_FILES - actual_files)}, "
            f"extra={sorted(actual_files - OUTPUT_FILES)}"
        )
    specs = parse_model_specs(model_config, config_dir)
    spec_by_role = {spec.role: spec for spec in specs}
    frames = {str(row["image_id"]): row for row in manifest.get("frames", [])}
    if len(frames) != len(manifest.get("frames", [])):
        raise ValueError("capture manifest contains duplicate image_id")
    development = {source for source in frames if frame_splits[source] in {"train", "val"}}
    frozen_test = {source for source in frames if frame_splits[source] == "test"}
    if not development or not frozen_test:
        raise ValueError("verification requires non-empty development and frozen test partitions")

    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema") != SUMMARY_SCHEMA:
        raise ValueError("unsupported HBM preannotation summary schema")
    if (
        summary.get("blind_test_model_inference_run") is not False
        or summary.get("ground_truth") is not False
        or summary.get("motion_authorized") is not False
    ):
        raise ValueError("summary contains forbidden inference, truth, or motion claims")
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != OUTPUT_FILES - {"summary.json"}:
        raise ValueError("summary artifact index is incomplete or unknown")
    for name, record in artifacts.items():
        path = output_dir / name
        if not isinstance(record, dict) or set(record) != {"sha256", "bytes"}:
            raise ValueError(f"artifact record fields are invalid: {name}")
        if int(record["bytes"]) != path.stat().st_size or str(record["sha256"]) != sha256_file(path):
            raise ValueError(f"artifact hash or byte count changed: {name}")

    prelabels = json.loads((output_dir / "prelabels_coco.json").read_text(encoding="utf-8"))
    info = prelabels.get("info", {})
    if (
        info.get("schema") != PRELABEL_SCHEMA
        or info.get("test_model_inference_run") is not False
        or info.get("ground_truth") is not False
        or info.get("motion_authorized") is not False
    ):
        raise ValueError("prelabel COCO contains unsupported schema or qualification claims")
    category_by_id = {
        int(row["id"]): str(row["name"]) for row in prelabels.get("categories", [])
    }
    if category_by_id != {value: key for key, value in CATEGORIES.items()}:
        raise ValueError("prelabel COCO taxonomy differs from the frozen four classes")
    image_by_numeric_id: dict[int, str] = {}
    for image in prelabels.get("images", []):
        numeric = int(image["id"])
        source = str(image["source_image_id"])
        if numeric in image_by_numeric_id or source in image_by_numeric_id.values():
            raise ValueError("prelabel COCO contains duplicate image identity")
        image_by_numeric_id[numeric] = source
    if set(image_by_numeric_id.values()) != development:
        raise ValueError("prelabel COCO images must exactly equal train+val")
    for annotation in prelabels.get("annotations", []):
        source = image_by_numeric_id.get(int(annotation["image_id"]))
        if source is None or source in frozen_test:
            raise ValueError("prelabel annotation references an unknown or test image")
        role = str(annotation.get("source_model", ""))
        spec = spec_by_role.get(role)
        if spec is None or annotation.get("model_sha256") != spec.sha256:
            raise ValueError("prelabel annotation model role or SHA-256 is invalid")
        source_class = str(annotation.get("source_class", ""))
        target_label = spec.label_map.get(source_class)
        if target_label is None or category_by_id.get(int(annotation["category_id"])) != target_label:
            raise ValueError("prelabel annotation source-to-target class mapping is invalid")
        if annotation.get("review_status") != "unreviewed_model_suggestion":
            raise ValueError("prelabel annotation is missing unreviewed suggestion status")

    blind = json.loads(
        (output_dir / "blind_test_annotation_coco.json").read_text(encoding="utf-8")
    )
    blind_sources = {str(row["source_image_id"]) for row in blind.get("images", [])}
    if blind_sources != frozen_test or blind.get("annotations") != []:
        raise ValueError("blind-test package must contain exactly test images and zero annotations")
    blind_info = blind.get("info", {})
    if (
        blind_info.get("model_inference_run") is not False
        or blind_info.get("model_output_embedded") is not False
        or blind_info.get("ground_truth") is not False
    ):
        raise ValueError("blind-test package contains forbidden model or truth claims")

    records: dict[str, dict[str, Any]] = {}
    with (output_dir / "inference_records.jsonl").open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid inference JSONL at line {line_number}") from error
            if row.get("schema") != INFERENCE_RECORD_SCHEMA:
                raise ValueError("unsupported inference record schema")
            source = str(row.get("source_image_id", ""))
            if source in records:
                raise ValueError("duplicate inference record image")
            if source in frozen_test or source not in development:
                raise ValueError("inference record contains a frozen test or unknown image")
            if row.get("ground_truth") is not False or row.get("motion_authorized") is not False:
                raise ValueError("inference record contains forbidden qualification claims")
            models = row.get("models")
            if not isinstance(models, list) or {str(item.get("role")) for item in models} != set(spec_by_role):
                raise ValueError("inference record model roles are incomplete or unknown")
            for model in models:
                spec = spec_by_role[str(model["role"])]
                if model.get("model_sha256") != spec.sha256:
                    raise ValueError("inference record model SHA-256 differs from config")
            records[source] = row
    if set(records) != development:
        raise ValueError("inference record images must exactly equal train+val")

    with (output_dir / "review_queue.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        review_sources = [str(row["source_image_id"]) for row in csv.DictReader(stream)]
    if len(review_sources) != len(set(review_sources)) or set(review_sources) != development:
        raise ValueError("review queue images must exactly and uniquely equal train+val")
    if (
        int(summary.get("images_preannotated", -1)) != len(development)
        or int(summary.get("test_images_skipped", -1)) != len(frozen_test)
        or int(summary.get("blind_test_annotation_images", -1)) != len(frozen_test)
        or int(summary.get("annotations", -1)) != len(prelabels.get("annotations", []))
    ):
        raise ValueError("summary counts differ from verified artifacts")

    return {
        "schema": VERIFICATION_SCHEMA,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "output_directory": str(output_dir),
        "development_images": len(development),
        "frozen_test_images": len(frozen_test),
        "model_roles_per_development_image": len(spec_by_role),
        "verified_model_jobs": len(development) * len(spec_by_role),
        "annotations": len(prelabels.get("annotations", [])),
        "test_inference_records": 0,
        "blind_test_annotations": 0,
        "ground_truth": False,
        "target_vehicle_qualified": False,
        "motion_authorized": False,
        "summary_sha256": sha256_file(summary_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify partition isolation and artifact integrity of S100P HBM preannotations"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--preannotation-output", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    manifest_path = Path(args.capture_manifest).resolve()
    splits_path = Path(args.group_splits).resolve()
    config_path = Path(args.model_config).resolve()
    output_dir = Path(args.preannotation_output).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        group_splits = json.loads(splits_path.read_text(encoding="utf-8"))
        frame_splits = resolve_frame_splits(manifest, group_splits)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        report = verify_hbm_preannotation_outputs(
            manifest, frame_splits, config, config_path.parent, output_dir,
        )
        report.update({
            "capture_manifest_sha256": sha256_file(manifest_path),
            "group_splits_sha256": sha256_file(splits_path),
            "model_config_sha256": sha256_file(config_path),
        })
        if args.report:
            destination = Path(args.report).resolve()
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite verification report: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(destination)
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
