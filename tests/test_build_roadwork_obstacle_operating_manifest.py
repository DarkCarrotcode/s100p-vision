from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.build_roadwork_obstacle_operating_manifest import build_operating_manifest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    pt = tmp_path / "model.pt"
    onnx = tmp_path / "model.onnx"
    rendered = tmp_path / "smoke.jpg"
    pt.write_bytes(b"pt")
    onnx.write_bytes(b"onnx")
    rendered.write_bytes(b"image")
    base = tmp_path / "base.json"
    _write(base, {
        "schema": "roadwork-obstacle-s100p-candidate-manifest/1",
        "artifacts": {
            "pytorch": {"path": str(pt), "sha256": _sha(pt)},
            "floating_onnx": {"path": str(onnx), "sha256": _sha(onnx)},
        },
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    })
    operating = tmp_path / "operating.json"
    _write(operating, {
        "schema": "roadwork-obstacle-operating-point-selection/1",
        "model_sha256": _sha(pt),
        "balanced_f1_profile": {
            "class_thresholds": {
                "static_obstacle": 0.23, "dynamic_obstacle": 0.32
            },
            "micro_metrics": {"f1": 0.4},
        },
        "recall_constrained_profile": {"constraint_met_for_all_classes": True},
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    })
    smoke = tmp_path / "smoke.json"
    _write(smoke, {
        "model": str(onnx),
        "rendered": str(rendered),
        "task": "segment",
        "output_shapes": [[1]] * 10,
        "class_thresholds": {
            "static_obstacle": 0.23, "dynamic_obstacle": 0.32
        },
    })
    return base, operating, smoke


def test_operating_manifest_binds_thresholds_and_smoke(tmp_path: Path) -> None:
    base, operating, smoke = _fixture(tmp_path)
    report = build_operating_manifest(
        base, operating, smoke, tmp_path / "manifest.json"
    )
    assert report["balanced_f1_profile"]["class_thresholds"] == {
        "static_obstacle": 0.23, "dynamic_obstacle": 0.32
    }
    assert report["target_vehicle_deployment_eligible"] is False
    assert report["motion_authorized"] is False


def test_operating_manifest_rejects_threshold_or_model_drift(tmp_path: Path) -> None:
    base, operating, smoke = _fixture(tmp_path)
    payload = json.loads(smoke.read_text(encoding="utf-8"))
    payload["class_thresholds"]["dynamic_obstacle"] = 0.2
    _write(smoke, payload)
    with pytest.raises(ValueError, match="thresholds differ"):
        build_operating_manifest(base, operating, smoke, tmp_path / "manifest-a.json")

    base, operating, smoke = _fixture(tmp_path / "other")
    payload = json.loads(operating.read_text(encoding="utf-8"))
    payload["model_sha256"] = "0" * 64
    _write(operating, payload)
    with pytest.raises(ValueError, match="model differs"):
        build_operating_manifest(base, operating, smoke, tmp_path / "manifest-b.json")
