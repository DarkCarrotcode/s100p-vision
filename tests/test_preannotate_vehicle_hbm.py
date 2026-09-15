from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from cleaner_vision.tracker import CandidateDetection
from tools.preannotate_vehicle_hbm import (
    HbmModelSpec,
    generate_hbm_preannotations,
    parse_model_specs,
    publish_outputs,
)
from tools.verify_vehicle_hbm_preannotations import verify_hbm_preannotation_outputs


class FakeBackend:
    calls: list[Path] = []

    def __init__(self, _path, **kwargs) -> None:
        self.kwargs = kwargs

    def predict(self, image: Path):
        self.calls.append(Path(image))
        return [CandidateDetection(
            class_id=0,
            class_name="source_litter",
            score=0.2,
            bbox_xyxy_px=(1.0, 2.0, 11.0, 14.0),
        )], {
            "preprocess": 1.0,
            "inference": 2.0,
            "postprocess": 0.5,
            "total": 3.5,
        }


def fixture(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    rows = []
    for index, (source, split) in enumerate((
        ("train", "train"), ("val", "val"), ("test", "test")
    )):
        data = source.encode()
        (frames / f"{source}.jpg").write_bytes(data)
        rows.append({
            "image_id": source,
            "image": f"frames/{source}.jpg",
            "width": 32,
            "height": 24,
            "capture_group": f"group-{source}",
            "sha256": hashlib.sha256(data).hexdigest(),
            "timestamp_s": float(index),
        })
    model = tmp_path / "model.hbm"
    model.write_bytes(b"hbm")
    spec = HbmModelSpec(
        role="search",
        path=model,
        sha256=hashlib.sha256(b"hbm").hexdigest(),
        class_names=("source_litter",),
        included_class_names=("source_litter",),
        label_map={"source_litter": "litter"},
        confidence=0.01,
        nms_iou=0.55,
        segmentation=False,
        letterbox_pad_value=127,
        max_detections=100,
    )
    return {
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_sha256": "f" * 64,
        "frames": rows,
    }, {row["image_id"]: split for row, split in zip(rows, ("train", "val", "test"))}, spec


def config_for(spec: HbmModelSpec) -> dict:
    return {
        "schema": "cleaner.vision-hbm-preannotation-models/1.0",
        "status": "development",
        "coverage_gaps": [],
        "notes": [],
        "models": [{
            "role": spec.role,
            "path": str(spec.path),
            "sha256": spec.sha256,
            "class_names": list(spec.class_names),
            "included_class_names": list(spec.included_class_names),
            "label_map": spec.label_map,
            "confidence": spec.confidence,
            "nms_iou": spec.nms_iou,
            "segmentation": spec.segmentation,
            "letterbox_pad_value": spec.letterbox_pad_value,
            "max_detections": spec.max_detections,
        }],
    }


def test_hbm_preannotation_never_calls_backend_on_test(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    FakeBackend.calls = []

    result = generate_hbm_preannotations(
        manifest, splits, tmp_path, (spec,), backend_factory=FakeBackend,
    )

    assert [path.name for path in FakeBackend.calls] == ["train.jpg", "val.jpg"]
    assert [row["source_image_id"] for row in result["prelabels_coco"]["images"]] == [
        "train", "val"
    ]
    assert [row["source_image_id"] for row in result["blind_test_coco"]["images"]] == [
        "test"
    ]
    assert result["blind_test_coco"]["annotations"] == []
    assert result["summary"]["test_images_skipped"] == 1
    assert result["summary"]["blind_test_model_inference_run"] is False
    assert result["summary"]["ground_truth"] is False
    assert result["summary"]["motion_authorized"] is False


def test_tampered_test_fails_before_backend_construction(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    (tmp_path / "frames" / "test.jpg").write_bytes(b"tampered")
    constructed = []

    def factory(*args, **kwargs):
        constructed.append((args, kwargs))
        return FakeBackend(*args, **kwargs)

    with pytest.raises(ValueError, match="hash changed"):
        generate_hbm_preannotations(
            manifest, splits, tmp_path, (spec,), backend_factory=factory,
        )
    assert constructed == []


def test_model_hash_mismatch_fails_before_inference(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    bad = HbmModelSpec(**{**spec.__dict__, "sha256": "0" * 64})
    FakeBackend.calls = []
    with pytest.raises(ValueError, match="model hash changed"):
        generate_hbm_preannotations(
            manifest, splits, tmp_path, (bad,), backend_factory=FakeBackend,
        )
    assert FakeBackend.calls == []


def test_config_rejects_incomplete_mapping(tmp_path) -> None:
    model = tmp_path / "model.hbm"
    model.write_bytes(b"hbm")
    config = {
        "schema": "cleaner.vision-hbm-preannotation-models/1.0",
        "status": "development",
        "coverage_gaps": [],
        "notes": [],
        "models": [{
            "role": "search",
            "path": str(model),
            "sha256": hashlib.sha256(b"hbm").hexdigest(),
            "class_names": ["a", "b"],
            "included_class_names": ["a", "b"],
            "label_map": {"a": "litter"},
            "confidence": 0.01,
            "nms_iou": 0.55,
            "segmentation": False,
            "letterbox_pad_value": 127,
            "max_detections": 100,
        }],
    }
    with pytest.raises(ValueError, match="exactly cover"):
        parse_model_specs(config, tmp_path)


def test_publish_is_transactional_and_refuses_overwrite(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    result = generate_hbm_preannotations(
        manifest, splits, tmp_path, (spec,), backend_factory=FakeBackend,
    )
    output = tmp_path / "prelabels"

    publish_outputs(output, result)

    assert {path.name for path in output.iterdir()} == {
        "prelabels_coco.json", "blind_test_annotation_coco.json",
        "inference_records.jsonl", "review_queue.csv", "summary.json",
    }
    with pytest.raises(FileExistsError, match="overwrite"):
        publish_outputs(output, result)


def test_verifier_proves_partition_and_model_job_isolation(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    result = generate_hbm_preannotations(
        manifest, splits, tmp_path, (spec,), backend_factory=FakeBackend,
    )
    output = tmp_path / "prelabels"
    publish_outputs(output, result)

    report = verify_hbm_preannotation_outputs(
        manifest, splits, config_for(spec), tmp_path, output,
    )

    assert report["status"] == "passed"
    assert report["development_images"] == 2
    assert report["frozen_test_images"] == 1
    assert report["verified_model_jobs"] == 2
    assert report["test_inference_records"] == 0
    assert report["blind_test_annotations"] == 0


def test_verifier_rejects_tampered_artifact(tmp_path) -> None:
    manifest, splits, spec = fixture(tmp_path)
    result = generate_hbm_preannotations(
        manifest, splits, tmp_path, (spec,), backend_factory=FakeBackend,
    )
    output = tmp_path / "prelabels"
    publish_outputs(output, result)
    with (output / "inference_records.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")

    with pytest.raises(ValueError, match="hash or byte count changed"):
        verify_hbm_preannotation_outputs(
            manifest, splits, config_for(spec), tmp_path, output,
        )
