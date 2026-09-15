from __future__ import annotations

import pytest

import hashlib
import json
from pathlib import Path

from tools.build_lost_and_found_research_manifest import build_manifest, spread


def records(count: int) -> list[dict]:
    return [
        {"sequence": f"seq-{index // 2}", "image_sha256": f"{index:064x}"}
        for index in range(count)
    ]


def test_spread_is_deterministic_and_unique() -> None:
    chosen = spread(list(reversed(records(10))), 4)
    assert [row["image_sha256"] for row in chosen] == [f"{index:064x}" for index in (0, 2, 5, 7)]
    assert len({row["image_sha256"] for row in chosen}) == 4


@pytest.mark.parametrize("count", (0, 11))
def test_spread_rejects_invalid_count(count: int) -> None:
    with pytest.raises(ValueError):
        spread(records(10), count)


def test_build_manifest_binds_artifacts_and_train_only_calibration(tmp_path: Path) -> None:
    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    model = tmp_path / "model.pt"
    onnx = tmp_path / "model.onnx"
    model.write_bytes(b"pt")
    onnx.write_bytes(b"onnx")
    train_records = []
    for index in range(3):
        image = tmp_path / f"train-{index}.jpg"
        payload = f"image-{index}".encode()
        image.write_bytes(payload)
        train_records.append({
            "sequence": f"seq-{index}", "image": str(image), "image_sha256": digest(payload)
        })
    held_out = tmp_path / "val.jpg"
    held_out.write_bytes(b"val")
    conversion = tmp_path / "conversion.json"
    conversion.write_text(json.dumps({
        "schema": "lost-and-found-yolo-conversion/1",
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "splits": {
            "train": {"records": train_records},
            "val": {"records": [{"image_sha256": digest(b"val")}]},
            "test": {"records": []},
        },
    }), encoding="utf-8")
    family = tmp_path / "family.json"
    family.write_text(json.dumps({
        "schema": "lost-and-found-model-family-selection/1",
        "official_test_opened": False,
        "selected_model": str(model),
        "selected_model_sha256": digest(b"pt"),
        "selected_threshold": 0.2,
        "eligibility": {
            "commercial_training_or_deployment": False,
            "target_vehicle_deployment": False,
            "motion_authorized": False,
        },
    }), encoding="utf-8")
    export_report = tmp_path / "export.json"
    export_report.write_text(json.dumps({
        "source_model_sha256": digest(b"pt"),
        "output": str(onnx),
        "output_sha256": digest(b"onnx"),
        "input_shape": [1, 3, 384, 1024],
    }), encoding="utf-8")
    equivalence = tmp_path / "equivalence.json"
    equivalence.write_text(json.dumps({
        "passed": True,
        "task": "segment",
        "pytorch_sha256": digest(b"pt"),
        "onnx_sha256": digest(b"onnx"),
        "input_shape": [1, 3, 384, 1024],
    }), encoding="utf-8")

    manifest = build_manifest(
        conversion,
        family,
        equivalence,
        export_report,
        tmp_path / "calibration",
        tmp_path / "manifest.json",
        calibration_count=2,
    )
    assert len(manifest["calibration"]["images"]) == 2
    assert manifest["motion_authorized"] is False
    assert manifest["input_shape"] == [1, 3, 384, 1024]
