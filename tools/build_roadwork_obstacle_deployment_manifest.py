from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path, schema: str) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != schema:
        raise ValueError(f"{path.name} schema must be {schema}")
    return value


def _spread(records: list[dict], count: int) -> list[dict]:
    if count <= 0:
        raise ValueError("calibration image count must be positive")
    if len(records) < count:
        raise ValueError("not enough training records for the requested calibration set")
    ordered = sorted(records, key=lambda item: (item["source_group"], item["source_image_sha256"]))
    indices = [(index * len(ordered)) // count for index in range(count)]
    return [ordered[index] for index in indices]


def build_manifest(
    conversion_report_path: Path,
    checkpoint_selection_path: Path,
    evaluation_path: Path,
    equivalence_path: Path,
    pytorch_path: Path,
    onnx_path: Path,
    calibration_dir: Path,
    output: Path,
    *,
    calibration_images: int = 40,
) -> dict:
    paths = [
        conversion_report_path,
        checkpoint_selection_path,
        evaluation_path,
        equivalence_path,
        pytorch_path,
        onnx_path,
    ]
    paths = [path.resolve() for path in paths]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"required deployment evidence is missing: {path}")
    (
        conversion_report_path,
        checkpoint_selection_path,
        evaluation_path,
        equivalence_path,
        pytorch_path,
        onnx_path,
    ) = paths
    conversion = _load(conversion_report_path, "roadwork-obstacle-yolo-dataset/1")
    selection = _load(checkpoint_selection_path, "roadwork-obstacle-checkpoint-selection/1")
    evaluation = _load(evaluation_path, "roadwork-obstacle-candidate-evaluation/1")
    equivalence = json.loads(equivalence_path.read_text(encoding="utf-8"))
    if conversion.get("classes") != ["static_obstacle", "dynamic_obstacle"]:
        raise ValueError("conversion classes do not match the two-role obstacle contract")
    if conversion.get("candidate_training_eligible") is not True:
        raise ValueError("conversion is not candidate-training eligible")
    for name, report in (
        ("conversion", conversion),
        ("checkpoint selection", selection),
        ("evaluation", evaluation),
    ):
        if report.get("target_vehicle_deployment_eligible") is not False:
            raise ValueError(f"{name} must not claim target-vehicle deployment eligibility")
        if report.get("motion_authorized") is not False:
            raise ValueError(f"{name} must not authorize motion")
    pytorch_sha = sha256_file(pytorch_path)
    onnx_sha = sha256_file(onnx_path)
    if selection.get("selected_model_sha256") != pytorch_sha:
        raise ValueError("selected checkpoint hash does not match the deployment PyTorch file")
    if evaluation.get("model_sha256") != pytorch_sha:
        raise ValueError("evaluation model hash does not match the deployment PyTorch file")
    if evaluation.get("conversion_report_sha256") != sha256_file(conversion_report_path):
        raise ValueError("evaluation is not bound to the current conversion report")
    if equivalence.get("passed") is not True or equivalence.get("task") != "segment":
        raise ValueError("S100P split-head equivalence did not pass for segmentation")
    if equivalence.get("pytorch_sha256") != pytorch_sha:
        raise ValueError("equivalence PyTorch hash does not match the deployment model")
    if equivalence.get("onnx_sha256") != onnx_sha:
        raise ValueError("equivalence ONNX hash does not match the deployment model")

    train_records = conversion["splits"]["train"]["records"]
    val_hashes = {
        record["source_image_sha256"] for record in conversion["splits"]["val"]["records"]
    }
    selected = _spread(train_records, calibration_images)
    if any(record["source_image_sha256"] in val_hashes for record in selected):
        raise ValueError("calibration selection contains validation image content")
    calibration_dir = calibration_dir.resolve()
    if calibration_dir.exists() and any(calibration_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty calibration dir: {calibration_dir}")
    calibration_dir.mkdir(parents=True, exist_ok=True)
    calibration_records = []
    for index, record in enumerate(selected):
        source = Path(record["image"]).resolve()
        if sha256_file(source) != record["source_image_sha256"]:
            raise ValueError(f"converted training image hash drift: {source}")
        destination = calibration_dir / f"{index:03d}_{source.name}"
        shutil.copy2(source, destination)
        calibration_records.append({
            "source_group": record["source_group"],
            "source_image_sha256": record["source_image_sha256"],
            "path": str(destination),
            "sha256": sha256_file(destination),
        })

    manifest = {
        "schema": "roadwork-obstacle-s100p-candidate-manifest/1",
        "role": "ROADWork source-domain obstacle pretraining candidate only",
        "classes": ["static_obstacle", "dynamic_obstacle"],
        "input_shape": [1, 3, 640, 640],
        "outputs": [
            [1, 80, 80, 2], [1, 80, 80, 64], [1, 80, 80, 32],
            [1, 40, 40, 2], [1, 40, 40, 64], [1, 40, 40, 32],
            [1, 20, 20, 2], [1, 20, 20, 64], [1, 20, 20, 32],
            [1, 160, 160, 32],
        ],
        "artifacts": {
            "pytorch": {"path": str(pytorch_path), "sha256": pytorch_sha},
            "floating_onnx": {"path": str(onnx_path), "sha256": onnx_sha},
        },
        "evidence": {
            "conversion_report": {
                "path": str(conversion_report_path),
                "sha256": sha256_file(conversion_report_path),
            },
            "checkpoint_selection": {
                "path": str(checkpoint_selection_path),
                "sha256": sha256_file(checkpoint_selection_path),
            },
            "source_validation_evaluation": {
                "path": str(evaluation_path),
                "sha256": sha256_file(evaluation_path),
            },
            "floating_head_equivalence": {
                "path": str(equivalence_path),
                "sha256": sha256_file(equivalence_path),
            },
        },
        "calibration": {
            "selection": "deterministic spread across source-group/hash-sorted train records",
            "images": calibration_records,
            "validation_sha_overlap": 0,
        },
        "deployment_status": {
            "floating_onnx_equivalence": "passed",
            "openexplore_int8_compile": "not_run",
            "hbm_generated": False,
            "quantized_accuracy": "not_run",
            "s100p_latency_power": "not_run",
            "qwen_concurrency": "not_run",
        },
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite deployment manifest: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a hash-bound ROADWork S100P candidate manifest")
    parser.add_argument("--conversion-report", required=True, type=Path)
    parser.add_argument("--checkpoint-selection", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--equivalence", required=True, type=Path)
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--calibration-images", type=int, default=40)
    args = parser.parse_args()
    report = build_manifest(
        args.conversion_report,
        args.checkpoint_selection,
        args.evaluation,
        args.equivalence,
        args.pytorch,
        args.onnx,
        args.calibration_dir,
        args.output,
        calibration_images=args.calibration_images,
    )
    print(json.dumps({
        "pytorch_sha256": report["artifacts"]["pytorch"]["sha256"],
        "onnx_sha256": report["artifacts"]["floating_onnx"]["sha256"],
        "calibration_images": len(report["calibration"]["images"]),
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
