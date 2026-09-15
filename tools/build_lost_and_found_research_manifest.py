from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spread(records: list[dict], count: int) -> list[dict]:
    if count <= 0 or len(records) < count:
        raise ValueError("calibration count must be positive and not exceed training records")
    ordered = sorted(records, key=lambda row: (row["sequence"], row["image_sha256"]))
    return [ordered[(index * len(ordered)) // count] for index in range(count)]


def load_json(path: Path, schema: str | None = None) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if schema is not None and value.get("schema") != schema:
        raise ValueError(f"{path.name} schema must be {schema}")
    return value


def build_manifest(
    conversion_path: Path,
    family_selection_path: Path,
    equivalence_path: Path,
    export_report_path: Path,
    calibration_dir: Path,
    output_path: Path,
    *,
    calibration_count: int = 40,
) -> dict:
    paths = [conversion_path, family_selection_path, equivalence_path, export_report_path]
    for path in paths:
        if not path.resolve().is_file():
            raise ValueError(f"required evidence missing: {path.resolve()}")
    conversion = load_json(conversion_path.resolve(), "lost-and-found-yolo-conversion/1")
    family = load_json(
        family_selection_path.resolve(), "lost-and-found-model-family-selection/1"
    )
    equivalence = load_json(equivalence_path.resolve())
    export_report = load_json(export_report_path.resolve())
    if conversion.get("commercial_training_or_deployment_eligible") is not False:
        raise ValueError("LostAndFound conversion must remain non-commercial")
    if conversion.get("target_vehicle_deployment_eligible") is not False:
        raise ValueError("LostAndFound conversion must reject target-vehicle deployment")
    if family.get("official_test_opened") is not False:
        raise ValueError("family selection must precede the official test")
    eligibility = family.get("eligibility", {})
    if any(eligibility.get(key) is not False for key in (
        "commercial_training_or_deployment", "target_vehicle_deployment", "motion_authorized"
    )):
        raise ValueError("family selection eligibility must be false")

    model = Path(family["selected_model"]).resolve()
    onnx = Path(export_report["output"]).resolve()
    if sha256(model) != family["selected_model_sha256"]:
        raise ValueError("family-selected model hash mismatch")
    if export_report["source_model_sha256"] != family["selected_model_sha256"]:
        raise ValueError("export is not bound to the family-selected model")
    if sha256(onnx) != export_report["output_sha256"]:
        raise ValueError("exported ONNX hash mismatch")
    if equivalence.get("passed") is not True or equivalence.get("task") != "segment":
        raise ValueError("floating split-head equivalence did not pass")
    if equivalence.get("pytorch_sha256") != family["selected_model_sha256"]:
        raise ValueError("equivalence model hash mismatch")
    if equivalence.get("onnx_sha256") != export_report["output_sha256"]:
        raise ValueError("equivalence ONNX hash mismatch")
    expected_shape = [1, 3, 384, 1024]
    if export_report.get("input_shape") != expected_shape or equivalence.get("input_shape") != expected_shape:
        raise ValueError("LostAndFound S100P candidate must use 1x3x384x1024")

    train_records = conversion["splits"]["train"]["records"]
    held_out_hashes = {
        row["image_sha256"]
        for split in ("val", "test")
        for row in conversion["splits"][split]["records"]
    }
    selected = spread(train_records, calibration_count)
    if any(row["image_sha256"] in held_out_hashes for row in selected):
        raise ValueError("calibration selection overlaps held-out image content")
    calibration_dir = calibration_dir.resolve()
    if calibration_dir.exists() and any(calibration_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty calibration dir: {calibration_dir}")
    calibration_dir.mkdir(parents=True, exist_ok=True)
    calibration = []
    for index, row in enumerate(selected):
        source = Path(row["image"]).resolve()
        if sha256(source) != row["image_sha256"]:
            raise ValueError(f"converted training image hash drift: {source}")
        destination = calibration_dir / f"{index:03d}_{source.name}"
        shutil.copy2(source, destination)
        calibration.append({
            "sequence": row["sequence"],
            "path": str(destination),
            "sha256": sha256(destination),
        })

    manifest = {
        "schema": "lost-and-found-s100p-research-candidate/1",
        "role": "non-commercial LostAndFound road-hazard research candidate only",
        "class_names": ["road_hazard"],
        "input_shape": expected_shape,
        "outputs": [
            [1, 48, 128, 1], [1, 48, 128, 64], [1, 48, 128, 32],
            [1, 24, 64, 1], [1, 24, 64, 64], [1, 24, 64, 32],
            [1, 12, 32, 1], [1, 12, 32, 64], [1, 12, 32, 32],
            [1, 96, 256, 32],
        ],
        "threshold": family["selected_threshold"],
        "artifacts": {
            "pytorch": {"path": str(model), "sha256": sha256(model)},
            "floating_onnx": {"path": str(onnx), "sha256": sha256(onnx)},
        },
        "evidence": {
            "conversion": {"path": str(conversion_path.resolve()), "sha256": sha256(conversion_path.resolve())},
            "family_selection": {"path": str(family_selection_path.resolve()), "sha256": sha256(family_selection_path.resolve())},
            "export_report": {"path": str(export_report_path.resolve()), "sha256": sha256(export_report_path.resolve())},
            "floating_equivalence": {"path": str(equivalence_path.resolve()), "sha256": sha256(equivalence_path.resolve())},
        },
        "calibration": {
            "selection": "deterministic spread over sequence/image-hash-sorted train records",
            "images": calibration,
            "held_out_sha_overlap": 0,
        },
        "deployment_status": {
            "floating_onnx_equivalence": "passed",
            "openexplore_int8_compile": "not_run",
            "hbm_generated": False,
            "quantized_accuracy": "not_run",
            "s100p_latency_power": "not_run",
            "qwen_concurrency": "not_run",
        },
        "license_scope": "LostAndFound non-commercial research only; no data or derivative commercial use",
        "commercial_training_or_deployment": False,
        "target_vehicle_deployment": False,
        "motion_authorized": False,
    }
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite manifest: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a hash-bound LostAndFound S100P research manifest")
    parser.add_argument("--conversion", required=True, type=Path)
    parser.add_argument("--family-selection", required=True, type=Path)
    parser.add_argument("--equivalence", required=True, type=Path)
    parser.add_argument("--export-report", required=True, type=Path)
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-count", type=int, default=40)
    args = parser.parse_args()
    result = build_manifest(
        args.conversion, args.family_selection, args.equivalence, args.export_report,
        args.calibration_dir, args.output, calibration_count=args.calibration_count,
    )
    print(json.dumps({
        "model_sha256": result["artifacts"]["pytorch"]["sha256"],
        "onnx_sha256": result["artifacts"]["floating_onnx"]["sha256"],
        "calibration_images": len(result["calibration"]["images"]),
        "commercial_training_or_deployment": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
