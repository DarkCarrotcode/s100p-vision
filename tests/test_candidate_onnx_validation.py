import hashlib
from pathlib import Path

import pytest

from tools.evaluate_candidate_onnx_validation import evaluate_classes, validate_bindings
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_onnx_thresholds import threshold_grid


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_files(tmp_path: Path):
    pytorch = tmp_path / "model.pt"
    onnx = tmp_path / "model.onnx"
    dataset = tmp_path / "dataset.yaml"
    dataset_report = tmp_path / "report.json"
    selection_report = tmp_path / "selection.json"
    threshold_report = tmp_path / "thresholds.json"
    equivalence_report = tmp_path / "equivalence.json"
    for path, data in (
        (pytorch, b"pt"), (onnx, b"onnx"), (dataset, b"yaml"),
        (dataset_report, b"report"),
    ):
        path.write_bytes(data)
    selection = {
        "schema": "sanitation-candidate-checkpoint-selection/1",
        "selection_split": "val",
        "expected_runtime_classes": list(EXPECTED_CLASSES),
        "selected_model": str(pytorch),
        "selected_sha256": digest(pytorch),
    }
    selection_report.write_text(__import__("json").dumps(selection), encoding="utf-8")
    thresholds = {
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model_sha256": digest(pytorch),
        "dataset_yaml_sha256": digest(dataset),
        "dataset_report_sha256": digest(dataset_report),
        "checkpoint_selection_report_sha256": digest(selection_report),
        "classes": {
            name: {
                "threshold": 0.2,
                "minimum_recall": 0.5,
                "validation": {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
            }
            for name in EXPECTED_CLASSES
        },
    }
    threshold_report.write_text(__import__("json").dumps(thresholds), encoding="utf-8")
    equivalence = {
        "pytorch": str(pytorch),
        "pytorch_sha256": digest(pytorch),
        "onnx": str(onnx),
        "onnx_sha256": digest(onnx),
        "task": "detect",
        "passed": True,
    }
    equivalence_report.write_text(__import__("json").dumps(equivalence), encoding="utf-8")
    return {
        "pytorch": pytorch,
        "onnx": onnx,
        "dataset": dataset,
        "dataset_report": dataset_report,
        "selection_report": selection_report,
        "threshold_report": threshold_report,
        "equivalence_report": equivalence_report,
    }


def test_validation_onnx_bindings_accept_exact_hash_chain(tmp_path: Path) -> None:
    validate_bindings(**fixture_files(tmp_path))


def test_validation_onnx_bindings_reject_changed_model(tmp_path: Path) -> None:
    paths = fixture_files(tmp_path)
    paths["onnx"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="equivalence"):
        validate_bindings(**paths)


def test_runtime_metrics_compare_against_frozen_reference() -> None:
    thresholds = {
        "classes": {
            name: {
                "threshold": 0.2,
                "minimum_recall": 0.5,
                "validation": {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0},
            }
            for name in EXPECTED_CLASSES
        }
    }
    truth = [
        {"image_id": f"{index}.jpg", "label": label, "bbox_xyxy": [0, 0, 10, 10]}
        for index, label in enumerate(EXPECTED_CLASSES)
    ]
    predictions = [
        {**row, "score": 0.9} for row in truth
    ]
    rows = evaluate_classes(truth, predictions, thresholds)
    assert all(row["recall_constraint_met"] for row in rows.values())
    assert all(
        row["count_delta_onnx_minus_pytorch"] == {"tp": 0, "fp": 0, "fn": 0}
        for row in rows.values()
    )


def test_onnx_threshold_grid_is_decimal_stable_and_inclusive() -> None:
    assert threshold_grid(0.01, 0.05, 0.01) == [0.01, 0.02, 0.03, 0.04, 0.05]
    assert threshold_grid(0.01, 0.055, 0.02) == [0.01, 0.03, 0.05, 0.055]
