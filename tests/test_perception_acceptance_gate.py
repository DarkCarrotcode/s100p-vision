from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from sanitation_vision.cli import _load_target_perception_acceptance


ROLES = ("litter_search", "leaf_coverage", "obstacle_semantic")
CLASSES = ("litter", "leaf", "static_obstacle", "dynamic_obstacle")


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path: Path):
    contract = {
        "schema": "sanitation-s100p-hbm-runtime-contract/1",
        "model_name": "fixture",
    }
    contract_sha = hashlib.sha256(json.dumps(
        contract, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    frozen_models = {
        role: {
            "sha256": str(index) * 64,
            "runtime_backend": "s100p-hbm",
            "model_protocol": "semantic-logits" if role == "leaf_coverage" else "yolo-seg",
            "runtime_contract": contract,
            "runtime_contract_sha256": contract_sha,
        }
        for index, role in enumerate(ROLES, start=1)
    }
    thresholds = {
        "litter": 0.11,
        "leaf": 0.03,
        "static_obstacle": 0.20,
        "dynamic_obstacle": 0.20,
    }
    threshold_path = tmp_path / "thresholds.json"
    _write(threshold_path, {"fixture": True})
    requirements = {
        "minimum_test_frames": 1000,
        "minimum_empty_frames": 100,
        "minimum_dynamic_instances": 100,
        "minimum_instances_per_class": 100,
        "minimum_test_capture_groups": 10,
        "minimum_test_sessions": 3,
        "minimum_test_routes": 3,
        "minimum_class_capture_groups": 3,
        "minimum_condition_frames": 50,
        "minimum_condition_capture_groups": 3,
        "minimum_condition_garbage_instances": 20,
        "minimum_condition_obstacle_instances": 10,
        "minimum_condition_empty_frames": 10,
        "minimum_distance_instances": 50,
        "minimum_distance_capture_groups": 3,
        "required_distance_buckets": ["0-3m", "3-6m", "6-10m"],
        "required_metric": 0.95,
        "minimum_per_class_recall": 0.90,
        "minimum_condition_precision": 0.90,
        "minimum_condition_recall": 0.90,
        "minimum_obstacle_iou": 0.50,
        "maximum_fp_per_1000_frames": 50.0,
        "maximum_condition_empty_fp_per_1000_frames": 50.0,
    }
    report = {
        "schema": "sanitation-target-vehicle-acceptance/2",
        "profile": "acceptance",
        "evidence_scope": "target_vehicle",
        "dataset_fingerprint_sha256": "a" * 64,
        "passed": True,
        "test_frames": 1000,
        "empty_garbage_frames": 100,
        "dynamic_obstacle_instances": 100,
        "class_instance_counts": {name: 100 for name in CLASSES},
        "class_capture_group_counts": {name: 3 for name in CLASSES},
        "dataset_independence": {
            "capture_groups": 10,
            "sessions": 3,
            "routes": 3,
        },
        "required_distance_buckets": ["0-3m", "3-6m", "6-10m"],
        "thresholds": thresholds,
        "acceptance_requirements": requirements,
        "condition_slices": {
            name: {} for name in ("backlight", "wet", "leaf_pile", "shadow")
        },
        "checks": {},
        "provenance": {
            "valid": True,
            "problems": [],
            "thresholds_sha256": hashlib.sha256(
                threshold_path.read_bytes()
            ).hexdigest(),
            "runtime_backend": "s100p-hbm",
            "model_provenance": frozen_models,
        },
    }
    report_path = tmp_path / "perception_acceptance.json"
    checks = {
        "garbage_precision", "garbage_recall", "garbage_f1",
        "litter_recall", "leaf_recall", "leaf_mask_precision",
        "leaf_mask_recall", "leaf_mask_f1", "combined_obstacle_iou",
        "static_obstacle_recall", "dynamic_obstacle_recall",
        "garbage_fp_per_1000_frames", "empty_road_fp_per_1000_frames",
        "release_provenance", "thresholds_frozen_on_validation",
        "predictions_exact_test_set", "ground_truth_exact_test_set",
        "minimum_test_frames", "minimum_empty_frames",
        "minimum_dynamic_instances", "capture_provenance_complete",
        "capture_fingerprint_covers_provenance", "minimum_test_capture_groups",
        "minimum_test_sessions", "minimum_test_routes",
        "garbage_distance_complete",
    }
    for name in CLASSES:
        checks.update({
            f"minimum_{name}_instances", f"minimum_{name}_capture_groups"
        })
    for bucket in ("0-3m", "3-6m", "6-10m"):
        checks.update({
            f"distance_{bucket}_minimum_instances",
            f"distance_{bucket}_minimum_capture_groups",
            f"distance_{bucket}_recall",
        })
    for condition in ("backlight", "wet", "leaf_pile", "shadow"):
        checks.update({
            f"condition_{condition}_minimum_frames",
            f"condition_{condition}_minimum_capture_groups",
            f"condition_{condition}_minimum_garbage_instances",
            f"condition_{condition}_minimum_obstacle_instances",
            f"condition_{condition}_minimum_empty_frames",
            f"condition_{condition}_garbage_precision",
            f"condition_{condition}_garbage_recall",
            f"condition_{condition}_obstacle_recall",
            f"condition_{condition}_obstacle_iou",
            f"condition_{condition}_empty_fp_per_1000_frames",
        })
    report["checks"] = {name: True for name in checks}
    _write(report_path, report)
    threshold_provenance = {
        "dataset_fingerprint_sha256": "a" * 64,
        "model_provenance": frozen_models,
    }
    deployed = [
        {"role": role, **{
            name: frozen_models[role][name]
            for name in (
                "sha256", "runtime_backend", "model_protocol",
                "runtime_contract_sha256",
            )
        }}
        for role in ROLES
    ]
    return (
        report_path, threshold_path, thresholds, threshold_provenance, deployed, report
    )


def _load(fixture) -> dict:
    report_path, threshold_path, thresholds, provenance, deployed, _ = fixture
    return _load_target_perception_acceptance(
        str(report_path),
        thresholds_path=str(threshold_path),
        frozen_thresholds=thresholds,
        threshold_provenance=provenance,
        deployed_models=deployed,
    )


def test_target_perception_acceptance_binds_strict_test_and_three_hbms(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    loaded = _load(fixture)
    assert loaded["passed"] is True
    assert loaded["test_frames"] == 1000
    assert len(loaded["sha256"]) == 64


def test_target_perception_acceptance_rejects_weakened_metric_requirement(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    report_path, _, _, _, _, report = fixture
    changed = copy.deepcopy(report)
    changed["acceptance_requirements"]["required_metric"] = 0.80
    _write(report_path, changed)
    with pytest.raises(ValueError, match="weakens required minimum: required_metric"):
        _load(fixture)


def test_target_perception_acceptance_rejects_missing_strict_check(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    report_path, _, _, _, _, report = fixture
    changed = copy.deepcopy(report)
    changed["checks"].pop("empty_road_fp_per_1000_frames")
    _write(report_path, changed)
    with pytest.raises(ValueError, match="lacks strict checks"):
        _load(fixture)


def test_target_perception_acceptance_rejects_changed_hbm(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture[4][0]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="model differs from deployment"):
        _load(fixture)


def test_target_perception_acceptance_rejects_threshold_file_change(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path)
    fixture[1].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance differs"):
        _load(fixture)
