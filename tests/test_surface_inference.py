from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from sanitation_vision.geometry import CameraModel
from sanitation_vision.sequence import SequenceProcessor
from sanitation_vision.surface_inference import (
    OnnxTraversableSurfaceModel,
    S100PHbmTraversableSurfaceModel,
    SurfacePrediction,
)


class _FakeRuntime:
    def __init__(self) -> None:
        self.input = SimpleNamespace(
            name="images", shape=[1, 3, 4, 6], type="tensor(float)"
        )
        self.output = SimpleNamespace(
            name="surface_logits", shape=[1, 2, 4, 6], type="tensor(float)"
        )

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def run(self, output_names, inputs):
        assert output_names == ["surface_logits"]
        assert inputs["images"].shape == (1, 3, 4, 6)
        logits = np.zeros((1, 2, 4, 6), dtype=np.float32)
        logits[:, 1, :, :3] = -4.0
        logits[:, 1, :, 3:] = 4.0
        return [logits]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verification(model: Path, path: Path) -> None:
    path.write_text(json.dumps({
        "schema": "goose-traversable-surface-lraspp-onnx-verification/1",
        "semantic_role": "traversable_surface",
        "evidence_scope": "public_model_export",
        "passed": True,
        "onnx_sha256": _sha256(model),
        "onnx_bytes": model.stat().st_size,
        "input": {
            "name": "images", "shape": [1, 3, 4, 6], "type": "tensor(float)"
        },
        "output": {
            "name": "surface_logits", "shape": [1, 2, 4, 6], "type": "tensor(float)"
        },
        "frozen_threshold": 0.75,
        "metrics": {"threshold": 0.75, "iou": 0.8, "nontraversable_recall": 0.96},
        "requirements": {"minimum_traversable_iou": 0.5, "minimum_nontraversable_recall": 0.95},
    }), encoding="utf-8")


def test_onnx_surface_adapter_binds_report_and_resizes_logits(tmp_path: Path) -> None:
    model = tmp_path / "surface.onnx"
    model.write_bytes(b"test-surface-model")
    verification = tmp_path / "verification.json"
    _verification(model, verification)
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 8), (100, 120, 140)).save(image)

    adapter = OnnxTraversableSurfaceModel(
        str(model), str(verification), runtime=_FakeRuntime()
    )
    prediction = adapter.predict(str(image))

    assert prediction.mask.shape == (8, 12)
    assert prediction.mask.dtype == np.bool_
    assert not prediction.mask[:, :5].any()
    assert prediction.mask[:, 7:].all()
    assert prediction.provenance["model_sha256"] == _sha256(model)
    assert prediction.provenance["qualified_for_target_vehicle"] is False
    assert adapter.runtime_contract()["frozen_threshold"] == 0.75


def test_onnx_surface_adapter_rejects_model_hash_mismatch(tmp_path: Path) -> None:
    model = tmp_path / "surface.onnx"
    model.write_bytes(b"test-surface-model")
    verification = tmp_path / "verification.json"
    _verification(model, verification)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxTraversableSurfaceModel(
            str(model), str(verification), runtime=_FakeRuntime()
        )


class _FakeSurfaceModel:
    runtime_backend = "onnxruntime-cpu"

    def __init__(self, model_sha256: str = "2" * 64) -> None:
        self.model_sha256 = model_sha256

    @staticmethod
    def runtime_contract() -> dict:
        return {
            "schema": "sanitation-onnx-semantic-runtime-contract/1",
            "task": "traversable_surface_semantic_segmentation",
        }

    def predict(self, image_path: str) -> SurfacePrediction:
        mask = np.zeros((80, 100), dtype=bool)
        mask[:, :50] = True
        return SurfacePrediction(
            mask=mask,
            probability=mask.astype(np.float32),
            provenance={
                "kind": "test_surface_model",
                "qualified_for_target_vehicle": False,
            },
        )


class _FakeSurfaceHbmRuntime:
    def __init__(self, *, layout: str = "NCHW", integer: bool = False) -> None:
        self.model_names = ["surface"]
        # Deliberately declare UV first; the adapter must identify planes by shape.
        self.input_names = {"surface": ["input_uv", "input_y"]}
        self.input_shapes = {
            "surface": {
                "input_uv": [1, 2, 3, 2],
                "input_y": [1, 4, 6, 1],
            }
        }
        dtype = np.int8 if integer else np.float32
        logits = np.zeros((1, 2, 4, 6), dtype=dtype)
        logits[:, 1, :, :3] = -4
        logits[:, 1, :, 3:] = 4
        if layout == "NHWC":
            logits = logits.transpose(0, 2, 3, 1)
        self.output_names = {"surface": ["surface_logits"]}
        self.output_shapes = {
            "surface": {"surface_logits": list(logits.shape)}
        }
        self.input_dtypes = {
            "surface": {"input_uv": "uint8", "input_y": "uint8"}
        }
        self.output_dtypes = {
            "surface": {"surface_logits": str(logits.dtype)}
        }
        self.outputs = {"surface_logits": logits}
        self.last_feed = None

    def run(self, feed):
        self.last_feed = feed
        return {"surface": self.outputs}


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_s100p_surface_adapter_matches_planes_and_generates_mask(
    tmp_path: Path, layout: str
) -> None:
    model = tmp_path / "surface.hbm"
    model.write_bytes(b"surface-hbm-fixture")
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 8), (100, 120, 140)).save(image)
    runtime = _FakeSurfaceHbmRuntime(layout=layout)
    adapter = S100PHbmTraversableSurfaceModel(
        str(model), threshold=0.75, runtime=runtime
    )

    prediction = adapter.predict(str(image))

    assert prediction.mask.shape == (8, 12)
    assert not prediction.mask[:, :5].any()
    assert prediction.mask[:, 7:].all()
    assert runtime.last_feed["input_y"].shape == (1, 4, 6, 1)
    assert runtime.last_feed["input_uv"].shape == (1, 2, 3, 2)
    assert runtime.last_feed["input_y"].flags.c_contiguous
    assert runtime.last_feed["input_uv"].flags.c_contiguous
    contract = adapter.runtime_contract()
    assert contract["task"] == "traversable_surface_semantic_segmentation"
    assert contract["outputs_declared"][0]["layout"] == layout


def test_s100p_surface_runtime_contract_is_threshold_invariant(tmp_path: Path) -> None:
    model = tmp_path / "surface.hbm"
    model.write_bytes(b"surface-hbm-fixture")
    low = S100PHbmTraversableSurfaceModel(
        str(model), threshold=0.2, runtime=_FakeSurfaceHbmRuntime()
    )
    high = S100PHbmTraversableSurfaceModel(
        str(model), threshold=0.8, runtime=_FakeSurfaceHbmRuntime()
    )
    assert low.runtime_contract() == high.runtime_contract()


def test_s100p_surface_adapter_rejects_integer_logits(tmp_path: Path) -> None:
    model = tmp_path / "surface.hbm"
    model.write_bytes(b"surface-hbm-fixture")
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 8), "gray").save(image)
    adapter = S100PHbmTraversableSurfaceModel(
        str(model), threshold=0.75,
        runtime=_FakeSurfaceHbmRuntime(integer=True),
    )
    with pytest.raises(ValueError, match="integer logits"):
        adapter.predict(str(image))


def test_target_sequence_binds_online_hbm_surface_contract(tmp_path: Path) -> None:
    model = tmp_path / "surface.hbm"
    model.write_bytes(b"surface-hbm-fixture")
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 8), "gray").save(image)
    adapter = S100PHbmTraversableSurfaceModel(
        str(model), threshold=0.75, runtime=_FakeSurfaceHbmRuntime()
    )
    contract = adapter.runtime_contract()
    contract_sha256 = hashlib.sha256(json.dumps(
        contract, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    evidence = tmp_path / "surface_evidence.json"
    evidence.write_text(json.dumps({
        "schema": "sanitation-traversable-surface-test-evaluation/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "test_frames": 1000,
        "test_capture_groups": 10,
        "dataset_fingerprint_sha256": "1" * 64,
        "checks": {
            "traversable_iou": True,
            "nontraversable_recall": True,
            "minimum_test_frames": True,
            "minimum_test_capture_groups": True,
        },
        "frozen_threshold": 0.75,
        "metrics": {"threshold": 0.75, "iou": 0.8, "nontraversable_recall": 0.96},
        "requirements": {"minimum_traversable_iou": 0.5, "minimum_nontraversable_recall": 0.95, "minimum_test_frames": 1000, "minimum_test_capture_groups": 10},
        "inputs_sha256": {name: "2" * 64 for name in (
            "capture_manifest", "group_splits", "validation_evidence",
            "test_annotations", "test_predictions",
        )},
        "model_provenance": {
            "path": model.name,
            "sha256": _sha256(model),
            "runtime_backend": "s100p-hbm",
            "runtime_contract": contract,
            "runtime_contract_sha256": contract_sha256,
        },
    }), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "traversable_surface_evidence": {
            "path": evidence.name,
            "sha256": _sha256(evidence),
        },
        "pose_samples": [{"timestamp_s": 0.0}],
        "frames": [{
            "timestamp_s": 0.0,
            "image": image.name,
            "detections": [],
        }],
    }), encoding="utf-8")
    camera = CameraModel(12, 8, 10.0, 10.0, 6.0, 4.0, 1.0, 25.0, 15.0)

    records, _ = SequenceProcessor(
        camera,
        require_traversable_mask=True,
        surface_model=adapter,
    ).process_manifest(str(manifest), str(tmp_path / "output"), create_plan=False)

    surface = records[0]["traversable_surface"]
    assert surface["kind"] == "s100p_hbm_surface_model"
    assert surface["required"] is True
    assert surface["qualified_for_target_vehicle"] is True
    assert surface["sha256"] == _sha256(tmp_path / "output" / "surface_masks" / "000000.png")


def test_sequence_persists_generated_binary_surface_mask(tmp_path: Path) -> None:
    camera = CameraModel(100, 80, 80.0, 80.0, 50.0, 40.0, 1.0, 25.0, 15.0)
    image = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "gray").save(image)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "timestamp_s": 0.0,
        "image": image.name,
        "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
        "detections": [
            {"label": "litter", "score": 0.9, "bbox_xyxy": [60, 45, 90, 70]}
        ],
    }]), encoding="utf-8")
    output = tmp_path / "output"
    records, _ = SequenceProcessor(
        camera, surface_model=_FakeSurfaceModel()
    ).process_manifest(str(manifest), str(output), create_plan=False)

    mask_path = output / "surface_masks" / "000000.png"
    assert mask_path.is_file()
    assert set(np.unique(np.asarray(Image.open(mask_path)))) == {0, 255}
    assert records[0]["traversable_surface"]["kind"] == "test_surface_model"
    assert records[0]["traversable_surface"]["sha256"] == _sha256(mask_path)
    assert len(records[0]["surface_rejected"]) == 1


def test_public_surface_model_cannot_satisfy_required_target_masks(
    tmp_path: Path,
) -> None:
    camera = CameraModel(100, 80, 80.0, 80.0, 50.0, 40.0, 1.0, 25.0, 15.0)
    hbm = tmp_path / "surface.hbm"
    hbm.write_bytes(b"validated-hbm")
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({
        "schema": "sanitation-traversable-surface-test-evaluation/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "test_frames": 1000,
        "test_capture_groups": 10,
        "dataset_fingerprint_sha256": "1" * 64,
        "checks": {
            "traversable_iou": True,
            "nontraversable_recall": True,
            "minimum_test_frames": True,
            "minimum_test_capture_groups": True,
        },
        "frozen_threshold": 0.75,
        "metrics": {"threshold": 0.75, "iou": 0.8, "nontraversable_recall": 0.96},
        "requirements": {"minimum_traversable_iou": 0.5, "minimum_nontraversable_recall": 0.95, "minimum_test_frames": 1000, "minimum_test_capture_groups": 10},
        "inputs_sha256": {name: "2" * 64 for name in (
            "capture_manifest", "group_splits", "validation_evidence",
            "test_annotations", "test_predictions",
        )},
        "model_provenance": {
            "path": hbm.name,
            "sha256": _sha256(hbm),
            "runtime_backend": "s100p-hbm",
        },
    }), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "traversable_surface_evidence": {
            "path": evidence.name,
            "sha256": _sha256(evidence),
        },
        "pose_samples": [{"timestamp_s": 0.0}],
        "frames": [{"timestamp_s": 0.0, "detections": []}],
    }), encoding="utf-8")
    processor = SequenceProcessor(
        camera,
        require_traversable_mask=True,
        surface_model=_FakeSurfaceModel(_sha256(hbm)),
    )
    with pytest.raises(ValueError, match="does not match frozen-test-qualified HBM"):
        processor.process_manifest(str(manifest), str(tmp_path / "output"), create_plan=False)
