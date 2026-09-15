from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

from tools.report_cigwastenet_cross_domain import (
    build_comparison,
    computed_comparison_id,
)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_comparison_binds_model_threshold_and_opened_test(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    image = root / "images" / "test" / "a.png"
    Image.new("RGB", (32, 32), "gray").save(image)
    (root / "labels" / "test" / "a.txt").write_text(
        "0 0.5 0.5 0.25 0.125\n", encoding="utf-8"
    )
    (root / "dataset.yaml").write_text("names: [x]\n", encoding="utf-8")
    dataset_yaml_sha = hashlib.sha256((root / "dataset.yaml").read_bytes()).hexdigest()
    structural = tmp_path / "structural.json"
    write_json(structural, {
        "schema": "sanitation-yolo-obb-dataset-audit/1",
        "repository_commit": "a" * 40,
        "dataset_fingerprint_sha256": "source-fingerprint",
    })
    structural_sha = hashlib.sha256(structural.read_bytes()).hexdigest()
    dataset_report = tmp_path / "dataset_report.json"
    write_json(dataset_report, {
        "schema": "cigwastenet-litter-detection-diagnostic/1",
        "source_audit": {"sha256": structural_sha},
        "source_dataset_fingerprint_sha256": "source-fingerprint",
        "dataset_yaml": {"path": str(root / "dataset.yaml"), "sha256": dataset_yaml_sha},
        "dataset_fingerprint_sha256": "materialized-fingerprint",
    })
    semantic = tmp_path / "semantic.json"
    write_json(semantic, {
        "schema": "dataset-semantic-alignment-report/1",
        "qualified": False,
        "decision": "pending",
    })
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    threshold = tmp_path / "threshold.json"
    write_json(threshold, {
        "model": str(model),
        "selected_confidence": 0.2,
        "selection_rule": "validation only",
    })
    evaluation = tmp_path / "evaluation.json"
    write_json(evaluation, {
        "model": str(model),
        "dataset_root": str(root),
        "split": "test",
        "confidence": 0.2,
        "ground_truth_count": 1,
        "prediction_count": 1,
        "metrics": {
            "tp": 1, "fp": 0, "fn": 0,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
        },
    })
    report = build_comparison(
        dataset_report,
        structural,
        semantic,
        [f"candidate|{evaluation}|{threshold}"],
        image_size=640,
    )
    assert report["comparison_id"] == computed_comparison_id(report)
    assert report["test_protocol"][
        "test_must_not_be_used_for_future_threshold_or_checkpoint_selection"
    ] is True
    assert report["runs"][0]["model_sha256"] == hashlib.sha256(b"model").hexdigest()
    assert report["target_size_distribution"]["instances"] == 1
