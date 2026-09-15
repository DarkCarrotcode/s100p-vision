import hashlib
import json
from pathlib import Path

import pytest

from tools.build_candidate_board_profile_manifest import validate_profile_bindings
from tools.select_candidate_checkpoint import EXPECTED_CLASSES


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def fixtures(tmp_path: Path) -> dict[str, Path]:
    dataset_root = tmp_path / "dataset"
    train_root = dataset_root / "images" / "train"
    train_root.mkdir(parents=True)
    paths = {
        "pytorch": tmp_path / "model.pt",
        "onnx": tmp_path / "model.onnx",
        "dataset": dataset_root / "dataset.yaml",
        "dataset_report": dataset_root / "report.json",
        "selection_report": tmp_path / "selection.json",
        "pytorch_threshold_report": tmp_path / "pt_thresholds.json",
        "equivalence_report": tmp_path / "equivalence.json",
        "onnx_validation_report": tmp_path / "onnx_validation.json",
        "onnx_threshold_report": tmp_path / "onnx_thresholds.json",
        "calibration_manifest": tmp_path / "calibration.json",
    }
    for key in ("pytorch", "onnx", "dataset", "dataset_report"):
        paths[key].write_bytes(key.encode())
    selection = {
        "schema": "sanitation-candidate-checkpoint-selection/1",
        "selection_split": "val",
        "expected_runtime_classes": list(EXPECTED_CLASSES),
        "selected_model": str(paths["pytorch"]),
        "selected_sha256": digest(paths["pytorch"]),
    }
    write_json(paths["selection_report"], selection)
    pt_thresholds = {
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model_sha256": digest(paths["pytorch"]),
        "dataset_yaml_sha256": digest(paths["dataset"]),
        "dataset_report_sha256": digest(paths["dataset_report"]),
        "checkpoint_selection_report_sha256": digest(paths["selection_report"]),
        "classes": {name: {"threshold": 0.2} for name in EXPECTED_CLASSES},
    }
    write_json(paths["pytorch_threshold_report"], pt_thresholds)
    equivalence = {
        "pytorch": str(paths["pytorch"]),
        "pytorch_sha256": digest(paths["pytorch"]),
        "onnx": str(paths["onnx"]),
        "onnx_sha256": digest(paths["onnx"]),
        "task": "detect",
        "passed": True,
    }
    write_json(paths["equivalence_report"], equivalence)
    artifact_keys = {
        "pytorch": "pytorch",
        "onnx": "onnx",
        "dataset": "dataset",
        "dataset_report": "dataset_report",
        "selection_report": "selection_report",
        "threshold_report": "pytorch_threshold_report",
        "equivalence_report": "equivalence_report",
    }
    onnx_validation = {
        "schema": "sanitation-candidate-onnx-validation/1",
        "split": "val",
        "public_test_evaluated": False,
        "artifacts": {
            output_name: {"sha256": digest(paths[path_name])}
            for output_name, path_name in artifact_keys.items()
        },
    }
    write_json(paths["onnx_validation_report"], onnx_validation)
    onnx_thresholds = {
        "schema": "sanitation-candidate-onnx-thresholds/1",
        "selection_split": "val",
        "public_test_evaluated": False,
        "pytorch_sha256": digest(paths["pytorch"]),
        "onnx_sha256": digest(paths["onnx"]),
        "dataset_yaml_sha256": digest(paths["dataset"]),
        "dataset_report_sha256": digest(paths["dataset_report"]),
        "checkpoint_selection_report_sha256": digest(paths["selection_report"]),
        "pytorch_threshold_report_sha256": digest(paths["pytorch_threshold_report"]),
        "equivalence_report_sha256": digest(paths["equivalence_report"]),
        "classes": {name: {"threshold": 0.2} for name in EXPECTED_CLASSES},
        "all_recall_constraints_met": True,
    }
    write_json(paths["onnx_threshold_report"], onnx_thresholds)
    images = []
    for index in range(20):
        source = train_root / f"source_{index}.jpg"
        destination = tmp_path / f"calibration_{index}.jpg"
        payload = f"image-{index}".encode()
        source.write_bytes(payload)
        destination.write_bytes(payload)
        images.append({
            "source_path": str(source),
            "destination": str(destination),
            "sha256": digest(source),
        })
    write_json(paths["calibration_manifest"], {"image_count": 20, "images": images})
    return paths


def test_profile_manifest_accepts_test_sealed_hash_chain(tmp_path: Path) -> None:
    validate_profile_bindings(fixtures(tmp_path))


def test_profile_manifest_rejects_opened_test_claim(tmp_path: Path) -> None:
    paths = fixtures(tmp_path)
    payload = json.loads(paths["onnx_threshold_report"].read_text())
    payload["public_test_evaluated"] = True
    write_json(paths["onnx_threshold_report"], payload)
    with pytest.raises(ValueError, match="ONNX threshold"):
        validate_profile_bindings(paths)


def test_profile_manifest_rejects_nontraining_calibration_source(tmp_path: Path) -> None:
    paths = fixtures(tmp_path)
    payload = json.loads(paths["calibration_manifest"].read_text())
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    payload["images"][0]["source_path"] = str(outside)
    payload["images"][0]["destination"] = str(outside)
    payload["images"][0]["sha256"] = digest(outside)
    write_json(paths["calibration_manifest"], payload)
    with pytest.raises(ValueError, match="train-only"):
        validate_profile_bindings(paths)
