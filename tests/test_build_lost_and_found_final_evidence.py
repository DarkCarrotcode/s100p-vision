import hashlib
import json
from pathlib import Path

import pytest

from tools.build_lost_and_found_final_evidence import build


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(tmp_path: Path) -> tuple[Path, ...]:
    model_hash = "model"
    conversion = write(tmp_path / "conversion.json", {"complete": True})
    family = write(tmp_path / "family.json", {
        "schema": "lost-and-found-model-family-selection/1",
        "official_test_opened": False,
        "selected_model_sha256": model_hash,
        "selected_threshold": 0.3,
    })
    common = {
        "schema": "lost-and-found-candidate-evaluation/1",
        "model": "model.pt",
        "model_sha256": model_hash,
        "conversion_report_sha256": digest(conversion),
        "selected": {
            "threshold": 0.3,
            "pixel": {"precision": .8, "recall": .7, "f1": .75, "iou": .6},
            "components_iou_0_25": {
                "precision": .9, "recall": .8, "f1": .85,
                "counts": {"truth_components": 0},
            },
            "components_iou_0_50": {
                "precision": .8, "recall": .7, "f1": .75,
                "counts": {"truth_components": 0},
            },
        },
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    validation_value = dict(common, split="val", threshold_selected_on_this_split=True,
        validation_evidence_method="content_identity_rebind_without_new_inference",
        official_test_evaluated=False, images=2, sequences=1)
    validation = write(tmp_path / "validation.json", validation_value)
    test_selected = json.loads(json.dumps(common["selected"]))
    test_selected["pixel"]["f1"] = .70
    test_value = dict(common, split="test", threshold_selected_on_this_split=False,
        selected=test_selected, images=3, sequences=2,
        frozen_validation_report_sha256=digest(validation))
    test = write(tmp_path / "test.json", test_value)
    archive = write(tmp_path / "archive.json", {
        "schema": "zip-archive-integrity/1", "passed": True, "bad_member": None, "sha256": "archive"
    })
    stability = write(tmp_path / "stability.json", {
        "schema": "lost-and-found-conversion-stability/1", "passed": True,
        "official_test_complete": True, "complete": {"sha256": digest(conversion)}
    })
    export = write(tmp_path / "export.json", {
        "source_model_sha256": model_hash, "output": "model.onnx", "output_sha256": "onnx",
        "input_shape": [1, 3, 384, 1024]
    })
    equivalence = write(tmp_path / "equivalence.json", {
        "passed": True, "pytorch_sha256": model_hash, "onnx_sha256": "onnx"
    })
    geometry = write(tmp_path / "geometry.json", {
        "schema": "lost-and-found-resized-component-audit/1",
        "split": "test", "images": 3,
        "conversion_report_sha256": digest(conversion),
        "source_crop_components": 1,
        "resized_raster_components": 0,
        "differing_images": 1,
    })
    return family, validation, test, archive, stability, export, equivalence, geometry


def test_build_binds_evidence_and_computes_gap(tmp_path: Path) -> None:
    report = build(*files(tmp_path))
    assert report["official_test_evaluated_once"] is True
    assert report["test_minus_validation"]["pixel"]["f1"] == pytest.approx(-0.05)
    assert report["motion_authorized"] is False


def test_build_rejects_changed_frozen_validation(tmp_path: Path) -> None:
    paths = files(tmp_path)
    paths[1].write_text(paths[1].read_text() + " ")
    with pytest.raises(ValueError, match="not bound"):
        build(*paths)


def test_build_rejects_threshold_drift(tmp_path: Path) -> None:
    paths = files(tmp_path)
    value = json.loads(paths[2].read_text())
    value["selected"]["threshold"] = 0.4
    paths[2].write_text(json.dumps(value))
    with pytest.raises(ValueError, match="threshold"):
        build(*paths)
