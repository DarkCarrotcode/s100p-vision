from __future__ import annotations

import hashlib
import json

from pathlib import Path
import numpy as np

import pytest

from tools.prepare_vehicle_video import sha256_file
from tools.select_vehicle_thresholds import (
    select_class_threshold,
    select_semantic_leaf_threshold,
    validate_model_provenance,
)


def record(identifier: int, *, score: float = 1.0, x: float = 0.0) -> dict:
    return {
        "annotation_id": identifier,
        "image_id": "frame",
        "label": "litter",
        "bbox_xyxy": [x, 0, x + 10, 10],
        "polygons": [],
        "score": score,
        "distance_m": 2.0,
        "width": 100,
        "height": 100,
    }


def test_threshold_selects_best_f1_while_preserving_recall() -> None:
    truth = [record(1), record(2, x=20)]
    predictions = [record(11, score=0.9), record(12, score=0.8, x=20), record(13, score=0.2, x=60)]
    result = select_class_threshold(truth, predictions, "litter", [0.1, 0.5, 0.85], 0.9)
    assert result["constraint_met"]
    assert result["selected"]["threshold"] == 0.5
    assert result["selected"]["f1"] == 1.0


def test_threshold_reports_unmet_recall_instead_of_hiding_it() -> None:
    truth = [record(1), record(2, x=20)]
    predictions = [record(11, score=0.9)]
    result = select_class_threshold(truth, predictions, "litter", [0.1, 0.5], 0.9)
    assert not result["constraint_met"]
    assert result["selected"]["recall"] == 0.5


def _model_provenance(floor: float = 0.01) -> dict:
    contract = {
        "schema": "sanitation-s100p-hbm-runtime-contract/1",
        "model_name": "fixture",
    }
    contract_digest = hashlib.sha256(
        json.dumps(
            contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    return {
        role: {
            "sha256": character * 64,
            "inference_floor": floor,
            "runtime_backend": "s100p-hbm",
            "runtime_contract": contract,
            "runtime_contract_sha256": contract_digest,
            "model_protocol": {
                "litter_search": "yolo-detect",
                "leaf_coverage": "yolo-seg",
                "obstacle_semantic": "yolo-seg",
            }[role],
        }
        for role, character in (
            ("litter_search", "1"),
            ("leaf_coverage", "2"),
            ("obstacle_semantic", "3"),
        )
    }


def test_validation_provenance_accepts_floor_equal_to_sweep_minimum() -> None:
    assert validate_model_provenance(
        _model_provenance(), minimum_threshold=0.01
    )["litter_search"]["runtime_backend"] == "s100p-hbm"


def test_validation_provenance_rejects_truncated_score_sweep() -> None:
    with pytest.raises(ValueError, match="exceeds --minimum-threshold"):
        validate_model_provenance(
            _model_provenance(floor=0.05), minimum_threshold=0.01
        )


def test_validation_provenance_rejects_tampered_hbm_runtime_contract() -> None:
    provenance = _model_provenance()
    provenance["leaf_coverage"]["runtime_contract"]["model_name"] = "changed"
    with pytest.raises(ValueError, match="contract hash is invalid"):
        validate_model_provenance(provenance, minimum_threshold=0.01)


def test_validation_provenance_rejects_mixed_runtime_backends() -> None:
    provenance = _model_provenance()
    provenance["litter_search"].pop("runtime_contract")
    provenance["litter_search"].pop("runtime_contract_sha256")
    provenance["litter_search"]["runtime_backend"] = "ultralytics"
    with pytest.raises(ValueError, match="mixes runtime backends"):
        validate_model_provenance(provenance, minimum_threshold=0.01)


def test_semantic_leaf_threshold_uses_hashed_dense_probability(tmp_path: Path) -> None:
    sidecar = tmp_path / "leaf.npz"
    probability = np.asarray(
        [[0.9, 0.8, 0.4, 0.1], [0.9, 0.8, 0.4, 0.1]], dtype=np.float32
    )
    np.savez_compressed(
        sidecar,
        probability_u16=np.rint(probability * 65535).astype(np.uint16),
    )
    images = {
        "frame": {
            "source_image_id": "frame",
            "width": 4,
            "height": 2,
            "leaf_probability": {
                "schema": "sanitation-semantic-probability/1",
                "path": sidecar.name,
                "sha256": sha256_file(sidecar),
            },
        }
    }
    truth = [
        {
            "annotation_id": 1,
            "image_id": "frame",
            "label": "leaf",
            "polygons": [[0, 0, 1, 0, 1, 1, 0, 1]],
        }
    ]
    result = select_semantic_leaf_threshold(
        truth, images, tmp_path / "predictions.json", {"frame"}, [0.3, 0.7], 0.9
    )
    assert result["matching"] == "dense_pixel_union"
    assert result["selected"]["threshold"] == 0.7
    assert result["constraint_met"]


def test_semantic_leaf_threshold_rejects_changed_sidecar(tmp_path: Path) -> None:
    sidecar = tmp_path / "leaf.npz"
    np.savez_compressed(sidecar, probability_u16=np.zeros((2, 2), dtype=np.uint16))
    images = {
        "frame": {
            "width": 2,
            "height": 2,
            "leaf_probability": {
                "schema": "sanitation-semantic-probability/1",
                "path": sidecar.name,
                "sha256": "0" * 64,
            },
        }
    }
    with pytest.raises(ValueError, match="missing or changed"):
        select_semantic_leaf_threshold(
            [], images, tmp_path / "predictions.json", {"frame"}, [0.5], 0.9
        )
