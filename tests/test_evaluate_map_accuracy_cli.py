from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from tools.evaluate_map_accuracy import (
    load_pair_manifest,
    main,
    reproduce_target_map_acceptance,
    validate_distinct_pair_artifacts,
)


def write_grid(path: Path) -> None:
    grid = SemanticOccupancyGrid(
        GridConfig(width_m=2, height_m=2, resolution_m=0.1, origin_x_m=0, origin_y_m=0)
    )
    grid.static_log_odds[2:4, 2:4] = 4
    grid.save(str(path))


def manifest(tmp_path: Path) -> Path:
    write_grid(tmp_path / "truth.npz")
    write_grid(tmp_path / "prediction.npz")
    np.save(tmp_path / "valid.npy", np.ones((20, 20), dtype=np.uint8))
    np.save(tmp_path / "critical.npy", np.ones((20, 20), dtype=np.uint8))
    payload = {
        "schema": "sanitation-map-evaluation-manifest/1",
        "pairs": [
            {
                "pair_id": "p1",
                "truth_grid": "truth.npz",
                "prediction_grid": "prediction.npz",
                "valid_mask": "valid.npy",
                "critical_mask": "critical.npy",
                "truth_timestamp_s": 1.0,
                "prediction_timestamp_s": 1.01,
                "capture_group": "g1",
                "capture_session": "day1",
                "capture_route": "route1",
                "truth_frame_id": "local-map",
                "prediction_frame_id": "local-map",
                "truth_source": "survey_lidar",
            }
        ],
    }
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_pair_manifest_loads_valid_mask_and_provenance(tmp_path: Path) -> None:
    path = manifest(tmp_path)
    pairs, inputs = load_pair_manifest(path)
    assert len(pairs) == 1
    assert pairs[0].valid_mask is not None
    assert pairs[0].valid_mask.dtype == np.bool_
    assert pairs[0].capture_group == "g1"
    assert inputs[0]["truth_grid_sha256"]
    assert inputs[0]["valid_mask_sha256"]
    assert inputs[0]["critical_mask_sha256"]


def test_pair_manifest_rejects_path_escape(tmp_path: Path) -> None:
    path = manifest(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pairs"][0]["truth_grid"] = "../outside.npz"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        load_pair_manifest(path)


def test_target_cli_rejects_weakened_map_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = manifest(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "evaluate_map_accuracy.py",
        "--pair-manifest", str(path),
        "--output", str(tmp_path / "report.json"),
        "--evidence-scope", "target_vehicle",
        "--minimum-pairs", "1",
    ])
    with pytest.raises(SystemExit, match="may not be weakened"):
        main()


def test_target_cli_rejects_changed_truth_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = manifest(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "evaluate_map_accuracy.py",
        "--pair-manifest", str(path),
        "--output", str(tmp_path / "report.json"),
        "--evidence-scope", "target_vehicle",
        "--truth-obstacle-probability", "0.90",
    ])
    with pytest.raises(SystemExit, match="fixed thresholds may not be changed"):
        main()


def target_manifest(tmp_path: Path) -> Path:
    config = GridConfig(
        width_m=2, height_m=2, resolution_m=0.1, origin_x_m=0, origin_y_m=0
    )
    valid = np.ones((20, 20), dtype=np.uint8)
    valid[0, 0] = 0
    critical = np.zeros((20, 20), dtype=np.uint8)
    critical[1:6, 0:8] = 1
    np.save(tmp_path / "target-valid.npy", valid)
    np.save(tmp_path / "target-critical.npy", critical)
    pairs = []
    for index in range(100):
        truth = SemanticOccupancyGrid(config)
        prediction = SemanticOccupancyGrid(config)
        for grid in (truth, prediction):
            grid.static_log_odds[2:4, 2:4] = 4
            grid.dynamic_log_odds[10:12, 10:12] = 4
            grid.litter_score[15:17, 3:5] = 1
            grid.litter_score[19, 19] = index * 1e-4
        prediction.static_log_odds[0, 0] = 4
        truth_name = f"target-truth-{index:03d}.npz"
        prediction_name = f"target-prediction-{index:03d}.npz"
        truth.save(str(tmp_path / truth_name))
        prediction.save(str(tmp_path / prediction_name))
        pairs.append({
            "pair_id": f"target-{index:03d}",
            "truth_grid": truth_name,
            "prediction_grid": prediction_name,
            "valid_mask": "target-valid.npy",
            "critical_mask": "target-critical.npy",
            "truth_timestamp_s": float(index),
            "prediction_timestamp_s": float(index) + 0.01,
            "capture_group": f"group-{index % 10}",
            "capture_session": f"session-{index % 3}",
            "capture_route": f"route-{index % 3}",
            "truth_frame_id": "local-map",
            "prediction_frame_id": "local-map",
            "truth_source": "survey_lidar_manual",
        })
    path = tmp_path / "target-pairs.json"
    path.write_text(json.dumps({
        "schema": "sanitation-map-evaluation-manifest/1",
        "pairs": pairs,
    }), encoding="utf-8")
    return path


def test_target_map_report_is_recomputed_from_bound_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = target_manifest(tmp_path)
    output = tmp_path / "target-map-report.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_map_accuracy.py",
        "--pair-manifest", str(source),
        "--output", str(output),
        "--evidence-scope", "target_vehicle",
    ])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert reproduce_target_map_acceptance(payload) == payload
    payload["aggregate"]["combined_obstacle"]["recall"] = 0.999
    payload["acceptance_id"] = canonical_sha256({
        key: value for key, value in payload.items() if key != "acceptance_id"
    })
    with pytest.raises(ValueError, match="differs from reproduced"):
        reproduce_target_map_acceptance(payload)


def test_target_pair_artifact_set_cannot_be_reused(tmp_path: Path) -> None:
    path = manifest(tmp_path)
    _, inputs = load_pair_manifest(path)
    duplicate = [{**inputs[0], "pair_id": "another-id"}]
    with pytest.raises(ValueError, match="reuse the same"):
        validate_distinct_pair_artifacts([inputs[0], *duplicate])
