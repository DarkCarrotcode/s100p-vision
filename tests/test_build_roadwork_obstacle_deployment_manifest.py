from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.build_roadwork_obstacle_deployment_manifest import build_manifest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path: Path) -> dict[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    train = tmp_path / "train.jpg"
    validation = tmp_path / "val.jpg"
    pytorch = tmp_path / "candidate.pt"
    onnx = tmp_path / "candidate.onnx"
    train.write_bytes(b"train-image")
    validation.write_bytes(b"validation-image")
    pytorch.write_bytes(b"pytorch")
    onnx.write_bytes(b"onnx")
    conversion = tmp_path / "conversion_report.json"
    _write_json(conversion, {
        "schema": "roadwork-obstacle-yolo-dataset/1",
        "classes": ["static_obstacle", "dynamic_obstacle"],
        "candidate_training_eligible": True,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
        "splits": {
            "train": {"records": [{
                "image": str(train),
                "source_group": "train-group",
                "source_image_sha256": _sha(train),
            }]},
            "val": {"records": [{
                "image": str(validation),
                "source_group": "val-group",
                "source_image_sha256": _sha(validation),
            }]},
        },
    })
    selection = tmp_path / "selection.json"
    _write_json(selection, {
        "schema": "roadwork-obstacle-checkpoint-selection/1",
        "selected_model_sha256": _sha(pytorch),
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    })
    evaluation = tmp_path / "evaluation.json"
    _write_json(evaluation, {
        "schema": "roadwork-obstacle-candidate-evaluation/1",
        "model_sha256": _sha(pytorch),
        "conversion_report_sha256": _sha(conversion),
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    })
    equivalence = tmp_path / "equivalence.json"
    _write_json(equivalence, {
        "passed": True,
        "task": "segment",
        "pytorch_sha256": _sha(pytorch),
        "onnx_sha256": _sha(onnx),
    })
    return {
        "conversion": conversion,
        "selection": selection,
        "evaluation": evaluation,
        "equivalence": equivalence,
        "pytorch": pytorch,
        "onnx": onnx,
    }


def test_manifest_binds_candidate_and_train_only_calibration(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    manifest = build_manifest(
        files["conversion"],
        files["selection"],
        files["evaluation"],
        files["equivalence"],
        files["pytorch"],
        files["onnx"],
        tmp_path / "calibration",
        tmp_path / "manifest.json",
        calibration_images=1,
    )
    assert manifest["calibration"]["validation_sha_overlap"] == 0
    assert len(manifest["calibration"]["images"]) == 1
    assert manifest["deployment_status"]["hbm_generated"] is False
    assert manifest["target_vehicle_deployment_eligible"] is False
    assert manifest["motion_authorized"] is False


def test_manifest_rejects_model_or_public_safety_claim_drift(tmp_path: Path) -> None:
    files = _fixture(tmp_path)
    files["pytorch"].write_bytes(b"changed-model")
    with pytest.raises(ValueError, match="selected checkpoint hash"):
        build_manifest(
            files["conversion"], files["selection"], files["evaluation"],
            files["equivalence"], files["pytorch"], files["onnx"],
            tmp_path / "calibration-a", tmp_path / "manifest-a.json",
            calibration_images=1,
        )

    files = _fixture(tmp_path / "second")
    conversion = json.loads(files["conversion"].read_text(encoding="utf-8"))
    conversion["motion_authorized"] = True
    _write_json(files["conversion"], conversion)
    evaluation = json.loads(files["evaluation"].read_text(encoding="utf-8"))
    evaluation["conversion_report_sha256"] = _sha(files["conversion"])
    _write_json(files["evaluation"], evaluation)
    with pytest.raises(ValueError, match="must not authorize motion"):
        build_manifest(
            files["conversion"], files["selection"], files["evaluation"],
            files["equivalence"], files["pytorch"], files["onnx"],
            tmp_path / "calibration-b", tmp_path / "manifest-b.json",
            calibration_images=1,
        )

    files = _fixture(tmp_path / "third")
    selection = json.loads(files["selection"].read_text(encoding="utf-8"))
    selection["motion_authorized"] = True
    _write_json(files["selection"], selection)
    with pytest.raises(ValueError, match="checkpoint selection must not authorize motion"):
        build_manifest(
            files["conversion"], files["selection"], files["evaluation"],
            files["equivalence"], files["pytorch"], files["onnx"],
            tmp_path / "calibration-c", tmp_path / "manifest-c.json",
            calibration_images=1,
        )
