import hashlib
from pathlib import Path

import pytest

from tools.build_candidate_deployment_manifest import validate_bindings
from tools.select_candidate_checkpoint import EXPECTED_CLASSES


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(tmp_path: Path):
    pytorch = tmp_path / "model.pt"
    onnx = tmp_path / "model.onnx"
    calibration_image = tmp_path / "calibration.jpg"
    pytorch.write_bytes(b"pt")
    onnx.write_bytes(b"onnx")
    calibration_image.write_bytes(b"image")
    selection = {
        "schema": "sanitation-candidate-checkpoint-selection/1",
        "selection_split": "val",
        "expected_runtime_classes": list(EXPECTED_CLASSES),
        "selected_model": str(pytorch),
        "selected_sha256": digest(pytorch),
    }
    test_report = {
        "model_sha256": digest(pytorch),
        "split": "test",
        "test_usage_policy": "diagnostic only",
    }
    thresholds = {
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model_sha256": digest(pytorch),
        "classes": {name: {"threshold": 0.1} for name in EXPECTED_CLASSES},
    }
    equivalence = {
        "pytorch": str(pytorch),
        "onnx": str(onnx),
        "onnx_sha256": digest(onnx),
        "passed": True,
    }
    row = {"destination": str(calibration_image), "sha256": digest(calibration_image)}
    return pytorch, onnx, selection, thresholds, test_report, equivalence, {"images": [row] * 20}


def test_valid_bindings_are_accepted(tmp_path: Path) -> None:
    pytorch, onnx, selection, thresholds, test_report, equivalence, calibration = fixtures(tmp_path)
    validate_bindings(selection, thresholds, test_report, equivalence, calibration, pytorch=pytorch, onnx=onnx)


def test_changed_onnx_is_rejected(tmp_path: Path) -> None:
    pytorch, onnx, selection, thresholds, test_report, equivalence, calibration = fixtures(tmp_path)
    onnx.write_bytes(b"changed")
    with pytest.raises(ValueError, match="ONNX hash"):
        validate_bindings(selection, thresholds, test_report, equivalence, calibration, pytorch=pytorch, onnx=onnx)


def test_wrong_fixed_threshold_test_model_is_rejected(tmp_path: Path) -> None:
    pytorch, onnx, selection, thresholds, test_report, equivalence, calibration = fixtures(tmp_path)
    fixed = {
        "schema": "sanitation-candidate-fixed-threshold-test/1",
        "split": "test",
        "model_sha256": "wrong",
        "classes": {name: {} for name in EXPECTED_CLASSES},
        "test_usage_policy": "diagnostic only",
    }
    with pytest.raises(ValueError, match="fixed-threshold test"):
        validate_bindings(
            selection, thresholds, test_report, equivalence, calibration, fixed,
            pytorch=pytorch, onnx=onnx,
        )


def test_changed_fixed_threshold_is_rejected(tmp_path: Path) -> None:
    pytorch, onnx, selection, thresholds, test_report, equivalence, calibration = fixtures(tmp_path)
    fixed = {
        "schema": "sanitation-candidate-fixed-threshold-test/1",
        "split": "test",
        "model_sha256": digest(pytorch),
        "classes": {name: {"threshold": 0.2} for name in EXPECTED_CLASSES},
        "test_usage_policy": "diagnostic only",
    }
    with pytest.raises(ValueError, match="changed validation thresholds"):
        validate_bindings(
            selection, thresholds, test_report, equivalence, calibration, fixed,
            pytorch=pytorch, onnx=onnx,
        )
