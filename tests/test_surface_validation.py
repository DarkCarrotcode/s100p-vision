from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sanitation_vision.surface_inference import SurfacePrediction
from tools.build_surface_annotations import build_annotations
from tools.evaluate_surface_test import evaluate_test
from tools.predict_surface_test import run_test_predictions
from tools.predict_surface_validation import run_predictions
from tools.prepare_vehicle_video import sha256_file
from tools.select_surface_threshold import select_threshold


class _FakeHbmSurface:
    runtime_backend = "s100p-hbm"

    def __init__(self, model_path: Path, *, all_positive: bool = False) -> None:
        self.model_path = model_path.resolve()
        self.model_sha256 = sha256_file(self.model_path)
        self.all_positive = all_positive

    @staticmethod
    def runtime_contract() -> dict:
        return {
            "schema": "sanitation-s100p-hbm-runtime-contract/1",
            "model_name": "surface",
            "task": "traversable_surface_semantic_segmentation",
            "inputs": [
                {"name": "y", "shape": [1, 2, 4, 1], "dtype": "uint8"},
                {"name": "uv", "shape": [1, 1, 2, 2], "dtype": "uint8"},
            ],
            "outputs_declared": [
                {"name": "logits", "shape": [1, 2, 2, 4], "dtype": "float32"}
            ],
        }

    def predict(self, image_path: str) -> SurfacePrediction:
        probability = np.full((2, 4), 0.9 if self.all_positive else 0.1, dtype=np.float32)
        if not self.all_positive:
            probability[:, 2:] = 0.9
        return SurfacePrediction(
            mask=probability >= 0.5,
            probability=probability,
            provenance={"kind": "fake_hbm"},
        )


def _make_fixture(tmp_path: Path, *, all_positive: bool = False):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    rows = []
    for index, group in enumerate(("val_a", "val_b", "test_c")):
        image = frames_dir / f"frame_{index}.png"
        Image.new("RGB", (4, 2), (20 + index, 30, 40)).save(image)
        rows.append({
            "image_id": f"frame_{index}",
            "image": f"frames/{image.name}",
            "sha256": sha256_file(image),
            "width": 4,
            "height": 2,
            "capture_group": group,
        })
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps({
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_sha256": "1" * 64,
        "frames": rows,
    }), encoding="utf-8")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({
        "val_a": "val", "val_b": "val", "test_c": "test"
    }), encoding="utf-8")
    model_path = tmp_path / "surface.hbm"
    model_path.write_bytes(b"final-surface-hbm")
    prediction_dir = tmp_path / "predictions"
    model = _FakeHbmSurface(model_path, all_positive=all_positive)
    report = run_predictions(capture, splits, model, prediction_dir)
    assert report["validation_frames"] == 2
    assert {row["image_id"] for row in report["images"]} == {"frame_0", "frame_1"}

    masks_dir = tmp_path / "surface_masks"
    masks_dir.mkdir()
    annotation_rows = []
    truth = np.zeros((2, 4), dtype=np.uint8)
    truth[:, 2:] = 255
    for image_id in ("frame_0", "frame_1"):
        mask = masks_dir / f"{image_id}.png"
        Image.fromarray(truth, mode="L").save(mask)
        annotation_rows.append({
            "image_id": image_id,
            "capture_group": "val_a" if image_id == "frame_0" else "val_b",
            "image_sha256": rows[0 if image_id == "frame_0" else 1]["sha256"],
            "mask": f"surface_masks/{mask.name}",
            "mask_sha256": sha256_file(mask),
            "width": 4,
            "height": 2,
        })
    annotations = tmp_path / "surface_annotations.json"
    annotations.write_text(json.dumps({
        "schema": "sanitation-traversable-surface-annotations/1",
        "evidence_scope": "target_vehicle",
        "split": "val",
        "capture_dataset_fingerprint_sha256": "1" * 64,
        "reviewer": "Surface Reviewer",
        "reviewed_utc": "2026-09-07T08:00:00+08:00",
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture),
            "group_splits": sha256_file(splits),
        },
        "frames": annotation_rows,
    }), encoding="utf-8")
    return capture, splits, annotations, prediction_dir / "report.json"


def test_surface_hbm_validation_freezes_only_validation_threshold(tmp_path: Path) -> None:
    capture, splits, annotations, predictions = _make_fixture(tmp_path)
    output = tmp_path / "surface_evidence.json"
    evidence = select_threshold(
        capture, splits, annotations, predictions, output,
        minimum_threshold=0.1,
        maximum_threshold=0.9,
        step=0.1,
        minimum_traversable_iou=0.9,
        minimum_nontraversable_recall=0.9,
    )

    assert evidence["qualified"] is True
    assert evidence["frozen_threshold"] == pytest.approx(0.9)
    assert evidence["metrics"]["iou"] == pytest.approx(1.0)
    assert evidence["metrics"]["nontraversable_recall"] == pytest.approx(1.0)
    assert evidence["validation_frames"] == 2
    assert len(evidence["locked_masks"]) == 2
    assert len(evidence["locked_probabilities"]) == 2
    assert output.is_file()


def test_surface_threshold_report_stays_unqualified_when_constraint_fails(
    tmp_path: Path,
) -> None:
    capture, splits, annotations, predictions = _make_fixture(
        tmp_path, all_positive=True
    )
    evidence = select_threshold(
        capture, splits, annotations, predictions,
        tmp_path / "unqualified.json",
        minimum_threshold=0.1,
        maximum_threshold=0.9,
        step=0.1,
        minimum_traversable_iou=0.9,
        minimum_nontraversable_recall=0.9,
    )
    assert evidence["qualified"] is False
    assert evidence["constraints_met"]["nontraversable_recall"] is False


def test_surface_threshold_selection_rejects_test_mask_in_annotations(
    tmp_path: Path,
) -> None:
    capture, splits, annotations, predictions = _make_fixture(tmp_path)
    payload = json.loads(annotations.read_text(encoding="utf-8"))
    payload["frames"].append({
        "image_id": "frame_2",
        "mask": payload["frames"][0]["mask"],
        "mask_sha256": payload["frames"][0]["mask_sha256"],
    })
    annotations.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly all validation frames"):
        select_threshold(
            capture, splits, annotations, predictions, tmp_path / "evidence.json"
        )


def test_surface_threshold_selection_rejects_changed_image_provenance(
    tmp_path: Path,
) -> None:
    capture, splits, annotations, predictions = _make_fixture(tmp_path)
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    payload["images"][0]["image_sha256"] = "0" * 64
    predictions.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="image provenance differs"):
        select_threshold(
            capture, splits, annotations, predictions, tmp_path / "evidence.json"
        )


def test_build_surface_annotations_hash_binds_exact_validation_masks(
    tmp_path: Path,
) -> None:
    capture, splits, _, _ = _make_fixture(tmp_path)
    output = tmp_path / "built_surface_annotations.json"
    report = build_annotations(
        capture,
        splits,
        tmp_path / "surface_masks",
        output,
        split="val",
        reviewer="Surface Reviewer",
        reviewed_utc="2026-09-07T08:00:00+08:00",
    )

    assert report["split"] == "val"
    assert {row["image_id"] for row in report["frames"]} == {
        "frame_0", "frame_1"
    }
    assert all(len(row["mask_sha256"]) == 64 for row in report["frames"])
    assert all(row["traversable_pixels"] == 4 for row in report["frames"])
    assert output.is_file()


def test_build_surface_annotations_rejects_mask_from_frozen_test(
    tmp_path: Path,
) -> None:
    capture, splits, _, _ = _make_fixture(tmp_path)
    truth = np.zeros((2, 4), dtype=np.uint8)
    Image.fromarray(truth, mode="L").save(tmp_path / "surface_masks" / "frame_2.png")

    with pytest.raises(ValueError, match="exactly the selected split"):
        build_annotations(
            capture,
            splits,
            tmp_path / "surface_masks",
            tmp_path / "built_surface_annotations.json",
            split="val",
            reviewer="Surface Reviewer",
            reviewed_utc="2026-09-07T08:00:00+08:00",
        )


def _make_frozen_surface_test_fixture(tmp_path: Path):
    capture, splits, annotations, predictions = _make_fixture(tmp_path)
    evidence_path = tmp_path / "surface_evidence.json"
    select_threshold(
        capture,
        splits,
        annotations,
        predictions,
        evidence_path,
        minimum_threshold=0.1,
        maximum_threshold=0.9,
        step=0.1,
        minimum_traversable_iou=0.9,
        minimum_nontraversable_recall=0.9,
    )
    test_masks = tmp_path / "test_surface_masks"
    test_masks.mkdir()
    truth = np.zeros((2, 4), dtype=np.uint8)
    truth[:, 2:] = 255
    Image.fromarray(truth, mode="L").save(test_masks / "frame_2.png")
    test_annotations = tmp_path / "test_surface_annotations.json"
    build_annotations(
        capture,
        splits,
        test_masks,
        test_annotations,
        split="test",
        reviewer="Independent Test Reviewer",
        reviewed_utc="2026-09-07T09:00:00+08:00",
    )
    test_output = tmp_path / "test_predictions"
    model = _FakeHbmSurface(tmp_path / "surface.hbm")
    run_test_predictions(capture, splits, evidence_path, model, test_output)
    return (
        capture,
        splits,
        evidence_path,
        test_annotations,
        test_output / "report.json",
    )


def test_surface_frozen_test_is_inferred_without_truth_then_revealed_once(
    tmp_path: Path,
) -> None:
    capture, splits, evidence, annotations, predictions = (
        _make_frozen_surface_test_fixture(tmp_path)
    )
    prediction_report = json.loads(predictions.read_text(encoding="utf-8"))
    assert prediction_report["ground_truth_read_during_inference"] is False
    assert prediction_report["test_frames"] == 1
    assert prediction_report["frozen_threshold"] == pytest.approx(0.9)

    result = evaluate_test(
        capture,
        splits,
        evidence,
        annotations,
        predictions,
        tmp_path / "surface_test_evaluation.json",
        minimum_test_frames=1,
        minimum_test_capture_groups=1,
    )
    assert result["qualified"] is True
    assert result["metrics"]["iou"] == pytest.approx(1.0)
    assert result["metrics"]["nontraversable_recall"] == pytest.approx(1.0)
    assert result["test_frames"] == 1
    assert result["test_capture_groups"] == 1


def test_surface_test_evaluation_rejects_changed_probability_sidecar(
    tmp_path: Path,
) -> None:
    capture, splits, evidence, annotations, predictions = (
        _make_frozen_surface_test_fixture(tmp_path)
    )
    prediction_report = json.loads(predictions.read_text(encoding="utf-8"))
    sidecar = predictions.parent / prediction_report["images"][0]["probability"]["path"]
    sidecar.write_bytes(b"changed-after-inference")

    with pytest.raises(ValueError, match="probability is missing or changed"):
        evaluate_test(
            capture,
            splits,
            evidence,
            annotations,
            predictions,
            tmp_path / "surface_test_evaluation.json",
            minimum_test_frames=1,
            minimum_test_capture_groups=1,
        )


def test_surface_test_default_support_gate_rejects_tiny_fixture(
    tmp_path: Path,
) -> None:
    capture, splits, evidence, annotations, predictions = (
        _make_frozen_surface_test_fixture(tmp_path)
    )
    result = evaluate_test(
        capture,
        splits,
        evidence,
        annotations,
        predictions,
        tmp_path / "surface_test_evaluation.json",
    )
    assert result["qualified"] is False
    assert result["checks"]["minimum_test_frames"] is False
    assert result["checks"]["minimum_test_capture_groups"] is False


def test_surface_test_inference_rejects_unqualified_validation_evidence(
    tmp_path: Path,
) -> None:
    capture, splits, annotations, predictions = _make_fixture(tmp_path)
    evidence_path = tmp_path / "surface_evidence.json"
    select_threshold(
        capture,
        splits,
        annotations,
        predictions,
        evidence_path,
        minimum_threshold=0.1,
        maximum_threshold=0.9,
        step=0.1,
        minimum_traversable_iou=1.0,
        minimum_nontraversable_recall=1.0,
    )
    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    payload["qualified"] = False
    evidence_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="requires qualified"):
        run_test_predictions(
            capture,
            splits,
            evidence_path,
            _FakeHbmSurface(tmp_path / "surface.hbm"),
            tmp_path / "test_predictions",
        )
