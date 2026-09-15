from __future__ import annotations

from argparse import Namespace
import json

import pytest

from sanitation_vision.cli import (
    _model_provenance,
    _read_ground_plane,
    build_parser,
    effective_infer_map_score,
    _search_model_contract,
    _load_candidate_thresholds,
)


def _args(*, leaf: bool = False, obstacle: bool = False) -> Namespace:
    return Namespace(
        min_score=0.11,
        leaf_model="leaf.pt" if leaf else None,
        leaf_min_score=0.03,
        obstacle_model="obstacle.pt" if obstacle else None,
        obstacle_min_score=0.20,
    )


def test_map_gate_preserves_enabled_leaf_operating_point() -> None:
    assert effective_infer_map_score(_args(leaf=True, obstacle=True)) == 0.03


def test_map_gate_ignores_thresholds_for_disabled_models() -> None:
    assert effective_infer_map_score(_args()) == 0.11


def test_single_frame_cli_reads_released_plane_from_fit_report(tmp_path) -> None:
    report = tmp_path / "fit.json"
    report.write_text(json.dumps({
        "ground_plane_sample": {
            "timestamp_s": 1.0,
            "normal_vehicle_xyz": [0.0, 0.0, 1.0],
            "offset_m": 0.02,
            "confidence": 0.9,
            "source": "lidar_ransac_pca",
        }
    }), encoding="utf-8")
    plane = _read_ground_plane(str(report), required=True)
    assert plane.offset_m == 0.02
    assert plane.source == "lidar_ransac_pca"


def test_single_frame_cli_rejects_missing_or_unqualified_plane(tmp_path) -> None:
    with pytest.raises(ValueError, match="required"):
        _read_ground_plane(None, required=True)
    report = tmp_path / "failed.json"
    report.write_text(json.dumps({"ground_plane_sample": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="not qualified"):
        _read_ground_plane(str(report), required=True)
    low_confidence = tmp_path / "low_confidence.json"
    low_confidence.write_text(json.dumps({
        "normal_vehicle_xyz": [0.0, 0.0, 1.0],
        "confidence": 0.2,
        "source": "lidar_plane",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="confidence"):
        _read_ground_plane(str(low_confidence), required=True)


def test_replay_and_infer_parsers_offer_strict_ground_plane_flags() -> None:
    parser = build_parser()
    replay = parser.parse_args([
        "replay", "--image", "x.jpg", "--detections", "x.json",
        "--camera", "camera.json", "--output", "out", "--require-ground-plane",
    ])
    infer = parser.parse_args([
        "infer", "--image", "x.jpg", "--model", "x.pt",
        "--camera", "camera.json", "--output", "out", "--ground-plane", "plane.json",
    ])
    assert replay.require_ground_plane
    assert infer.ground_plane == "plane.json"


def test_sequence_parser_exposes_dynamic_prediction_controls() -> None:
    args = build_parser().parse_args([
        "sequence", "--manifest", "sequence.json", "--camera", "camera.json",
        "--output", "out", "--predict-dynamic-obstacles",
        "--dynamic-prediction-horizon", "3.0",
        "--dynamic-maximum-speed", "4.0",
    ])
    assert args.predict_dynamic_obstacles
    assert args.dynamic_prediction_horizon == 3.0
    assert args.dynamic_maximum_speed == 4.0


def test_sequence_parser_exposes_surface_runtime_backends() -> None:
    args = build_parser().parse_args([
        "sequence", "--manifest", "sequence.json", "--camera", "camera.json",
        "--output", "out", "--surface-model", "surface.hbm",
        "--surface-model-backend", "s100p-hbm", "--surface-threshold", "0.72",
    ])
    assert args.surface_model_backend == "s100p-hbm"
    assert args.surface_threshold == pytest.approx(0.72)


def test_sequence_parser_exposes_frozen_test_perception_acceptance() -> None:
    args = build_parser().parse_args([
        "sequence", "--manifest", "sequence.json", "--camera", "camera.json",
        "--output", "out", "--perception-acceptance", "acceptance.json",
    ])
    assert args.perception_acceptance == "acceptance.json"


def test_sequence_parser_exposes_exact_s100p_qwen_board_acceptance() -> None:
    args = build_parser().parse_args([
        "sequence", "--manifest", "sequence.json", "--camera", "camera.json",
        "--output", "out", "--board-acceptance", "board_acceptance.json",
    ])
    assert args.board_acceptance == "board_acceptance.json"


def test_infer_parser_exposes_semantic_leaf_protocol() -> None:
    args = build_parser().parse_args([
        "infer", "--image", "x.jpg", "--model", "search.pt",
        "--leaf-model", "leaf.onnx",
        "--leaf-model-protocol", "semantic-logits",
        "--camera", "camera.json", "--output", "out",
    ])
    assert args.leaf_model_protocol == "semantic-logits"


def test_model_provenance_records_leaf_protocol(tmp_path) -> None:
    model = tmp_path / "leaf.hbm"
    model.write_bytes(b"hbm")
    row = _model_provenance(
        "leaf_coverage",
        str(model),
        runtime_backend="s100p-hbm",
        model_protocol="semantic-logits",
    )
    assert row["model_protocol"] == "semantic-logits"


def test_candidate_search_contract_has_only_safe_runtime_roles() -> None:
    classes, role = _search_model_contract(Namespace(search_model_contract="candidate-plitter-v1"))
    assert role == "candidate_search"
    assert classes == ("candidate_plastic", "candidate_pile", "candidate_face_mask", "bin")
    assert "litter" not in classes and "leaf" not in classes


def test_candidate_cli_requires_explicit_timestamp_and_exposes_ttl() -> None:
    infer = build_parser().parse_args([
        "infer", "--image", "x.jpg", "--model", "candidate.pt",
        "--search-model-contract", "candidate-plitter-v1", "--timestamp-s", "3.5",
        "--candidate-thresholds", "thresholds.json",
        "--camera", "camera.json", "--output", "out",
    ])
    sequence = build_parser().parse_args([
        "sequence", "--manifest", "route.json", "--camera", "camera.json",
        "--output", "out", "--search-model-contract", "candidate-plitter-v1",
        "--candidate-litter-ttl", "7.0",
    ])
    assert infer.timestamp_s == 3.5
    assert sequence.candidate_litter_ttl == 7.0


def test_candidate_thresholds_bind_model_and_fail_closed_on_recall(tmp_path) -> None:
    import hashlib

    model = tmp_path / "candidate.pt"
    model.write_bytes(b"candidate")
    classes = {
        name: {"threshold": 0.1 + index * 0.01, "constraint_met": name != "bin"}
        for index, name in enumerate((
            "candidate_plastic", "candidate_pile", "candidate_face_mask", "bin"
        ))
    }
    report = tmp_path / "thresholds.json"
    report.write_text(json.dumps({
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "classes": classes,
        "all_recall_constraints_met": False,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="recall constraints"):
        _load_candidate_thresholds(str(report), str(model), allow_unqualified=False)
    values, provenance = _load_candidate_thresholds(
        str(report), str(model), allow_unqualified=True
    )
    assert values["bin"] == pytest.approx(0.13)
    assert provenance["qualified_override"] is True


def test_candidate_thresholds_reject_changed_model(tmp_path) -> None:
    model = tmp_path / "candidate.pt"
    model.write_bytes(b"changed")
    report = tmp_path / "thresholds.json"
    report.write_text(json.dumps({
        "schema": "sanitation-candidate-thresholds/1",
        "selection_split": "val",
        "model_sha256": "0" * 64,
        "classes": {
            name: {"threshold": 0.1, "constraint_met": True}
            for name in ("candidate_plastic", "candidate_pile", "candidate_face_mask", "bin")
        },
        "all_recall_constraints_met": True,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="model hash"):
        _load_candidate_thresholds(str(report), str(model), allow_unqualified=False)
