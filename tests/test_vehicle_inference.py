from __future__ import annotations

import pytest

import tools.vehicle_inference as vehicle_inference
from tools.vehicle_inference import assert_frozen_models_match, vehicle_model_provenance


def _provenance(backend: str = "s100p-hbm") -> dict:
    return {
        role: {"sha256": character * 64, "runtime_backend": backend}
        for role, character in (
            ("litter_search", "1"),
            ("leaf_coverage", "2"),
            ("obstacle_semantic", "3"),
        )
    }


def test_frozen_model_match_accepts_exact_hashes_and_backend() -> None:
    current = _provenance()
    assert_frozen_models_match({"model_provenance": _provenance()}, current)


def test_frozen_model_match_rejects_changed_compiled_artifact() -> None:
    current = _provenance()
    current["leaf_coverage"]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="leaf_coverage"):
        assert_frozen_models_match({"model_provenance": _provenance()}, current)


def test_frozen_model_match_rejects_backend_change() -> None:
    with pytest.raises(ValueError, match="runtime backend"):
        assert_frozen_models_match(
            {"model_provenance": _provenance("s100p-hbm")},
            _provenance("ultralytics"),
        )


def test_frozen_model_match_rejects_leaf_protocol_change() -> None:
    frozen = _provenance()
    current = _provenance()
    frozen["leaf_coverage"]["model_protocol"] = "yolo-seg"
    current["leaf_coverage"]["model_protocol"] = "semantic-logits"
    with pytest.raises(ValueError, match="model protocol"):
        assert_frozen_models_match({"model_provenance": frozen}, current)


def test_frozen_model_match_requires_and_compares_hbm_runtime_contract() -> None:
    frozen = _provenance()
    current = _provenance()
    for rows in (frozen, current):
        for row in rows.values():
            row["runtime_contract_sha256"] = "a" * 64
    assert_frozen_models_match(
        {"model_provenance": frozen}, current, require_runtime_contract=True
    )
    current["obstacle_semantic"]["runtime_contract_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="runtime contract"):
        assert_frozen_models_match(
            {"model_provenance": frozen}, current, require_runtime_contract=True
        )


def test_vehicle_model_provenance_hashes_runtime_contract(tmp_path) -> None:
    model = tmp_path / "model.hbm"
    model.write_bytes(b"hbm")

    class Detector:
        @staticmethod
        def runtime_contract() -> dict:
            return {
                "schema": "sanitation-s100p-hbm-runtime-contract/1",
                "model_name": "fixture",
            }

    provenance = vehicle_model_provenance(
        [("litter_search", model, 0.01, 500)],
        runtime_backend="s100p-hbm",
        detectors={"litter_search": Detector()},
    )["litter_search"]
    assert provenance["runtime_contract"]["model_name"] == "fixture"
    assert len(provenance["runtime_contract_sha256"]) == 64


def test_build_vehicle_detectors_selects_semantic_leaf_hbm(monkeypatch, tmp_path) -> None:
    calls = []

    class FakeYoloHbm:
        def __init__(self, path, **kwargs):
            calls.append(("yolo", path, kwargs))

    class FakeSemanticHbm:
        def __init__(self, path, **kwargs):
            calls.append(("semantic", path, kwargs))

    monkeypatch.setattr(vehicle_inference, "S100PHbmDetector", FakeYoloHbm)
    monkeypatch.setattr(
        vehicle_inference, "S100PHbmLeafCoverageDetector", FakeSemanticHbm
    )
    specs = [
        ("litter_search", tmp_path / "litter.hbm", 0.1, 10),
        ("leaf_coverage", tmp_path / "leaf.hbm", 0.3, 20),
        ("obstacle_semantic", tmp_path / "obstacle.hbm", 0.2, 30),
    ]
    detectors = vehicle_inference.build_vehicle_detectors(
        specs,
        runtime_backend="s100p-hbm",
        nms_iou=0.55,
        image_size=640,
        leaf_model_protocol="semantic-logits",
    )
    assert set(detectors) == {role for role, *_ in specs}
    assert [kind for kind, _, _ in calls] == ["yolo", "semantic", "yolo"]
    assert calls[1][2]["max_detections"] == 20


def test_vehicle_provenance_records_all_model_protocols(tmp_path) -> None:
    specs = []
    for role in ("litter_search", "leaf_coverage", "obstacle_semantic"):
        path = tmp_path / f"{role}.bin"
        path.write_bytes(role.encode())
        specs.append((role, path, 0.1, 10))
    provenance = vehicle_model_provenance(
        specs,
        runtime_backend="s100p-hbm",
        leaf_model_protocol="semantic-logits",
    )
    assert provenance["litter_search"]["model_protocol"] == "yolo-detect"
    assert provenance["leaf_coverage"]["model_protocol"] == "semantic-logits"
    assert provenance["obstacle_semantic"]["model_protocol"] == "yolo-seg"
