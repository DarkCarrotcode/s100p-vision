from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sanitation_vision.geometry import CameraModel, GroundPlane, Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.pipeline import PerceptionPipeline
from sanitation_vision.sequence import SequenceProcessor
from sanitation_vision.surface_gate import (
    evaluate_litter_surface_support,
    validate_traversable_mask,
)
from sanitation_vision.types import Detection


def _camera() -> CameraModel:
    return CameraModel(100, 80, 80.0, 80.0, 50.0, 40.0, 1.0, 25.0, 15.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_polygon_surface_gate_uses_instance_area() -> None:
    camera = _camera()
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:, :50] = True
    inside = Detection(
        "leaf", 0.9, (10, 45, 40, 70),
        ((10, 45), (40, 45), (40, 70), (10, 70)),
    )
    outside = Detection(
        "leaf", 0.9, (60, 45, 90, 70),
        ((60, 45), (90, 45), (90, 70), (60, 70)),
    )
    passed = evaluate_litter_surface_support(inside, mask, camera)
    failed = evaluate_litter_surface_support(outside, mask, camera)
    assert passed.passed and passed.fraction == pytest.approx(1.0)
    assert not failed.passed and failed.fraction == pytest.approx(0.0)
    assert passed.method == "visible_instance_polygon_area"
    excluded_payload = camera.to_dict()
    excluded_payload["excluded_image_polygons"] = [
        [[0, 40], [50, 40], [50, 80], [0, 80]],
    ]
    excluded_camera = CameraModel.from_dict(excluded_payload)
    excluded_camera.validate()
    self_hidden = evaluate_litter_surface_support(inside, mask, excluded_camera)
    assert not self_hidden.passed
    assert self_hidden.sample_count == 0


def test_box_surface_gate_uses_only_bottom_contact_points() -> None:
    camera = _camera()
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[60:, :51] = 255
    crossing = Detection("litter", 0.9, (40, 30, 60, 70))
    result = evaluate_litter_surface_support(crossing, mask, camera)
    assert result.method == "visible_contact_band_points"
    assert result.sample_count == 3
    assert result.traversable_count == 2
    assert result.fraction == pytest.approx(2 / 3)
    assert not result.passed


def test_surface_mask_validation_rejects_soft_probabilities() -> None:
    with pytest.raises(ValueError, match="only 0/1 or 0/255"):
        validate_traversable_mask(
            np.asarray([[0, 128], [255, 0]], dtype=np.uint8), width=2, height=2
        )


def test_failed_surface_gate_blocks_litter_but_not_obstacle_mapping() -> None:
    camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12, height_m=10, resolution_m=0.1,
        origin_x_m=-2, origin_y_m=-5,
    ))
    mask = np.zeros((480, 640), dtype=bool)
    mask[:, :320] = True
    pipeline = PerceptionPipeline(camera, grid, require_traversable_mask=True)
    accepted = pipeline.process(
        [
            Detection("litter", 0.95, (400, 330, 500, 440)),
            Detection("cone", 0.95, (260, 330, 310, 440)),
        ],
        Pose2D(), timestamp_s=0.0, traversable_image_mask=mask,
    )
    assert [row["map_kind"] for row in accepted] == ["static"]
    assert len(pipeline.last_surface_rejections) == 1
    assert pipeline.last_surface_rejections[0]["label"] == "litter"
    assert float(grid.litter_score.max()) == 0.0
    assert int(grid.static_hits.max()) == 1


def test_ground_visibility_can_subtract_camera_exclusion_polygon() -> None:
    payload = CameraModel(
        640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0
    ).to_dict()
    payload["excluded_image_polygons"] = [
        [[0, 400], [640, 400], [640, 480], [0, 480]],
    ]
    camera = CameraModel.from_dict(payload)
    camera.validate()
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=12, height_m=10, resolution_m=0.1,
        origin_x_m=-2, origin_y_m=-5,
    ))
    visible = PerceptionPipeline(camera, grid)._ground_visibility_mask(
        Pose2D(), GroundPlane()
    )
    assert visible.dtype == np.bool_
    assert visible.flags.writeable


def test_required_sequence_mask_and_evidence_are_hash_bound(tmp_path: Path) -> None:
    camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
    mask_path = tmp_path / "surface.png"
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[:, :320] = 255
    Image.fromarray(mask, mode="L").save(mask_path)
    evidence_path = tmp_path / "surface_evidence.json"
    model_path = tmp_path / "surface.hbm"
    model_path.write_bytes(b"surface-model")
    evidence_path.write_text(json.dumps({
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
            "path": model_path.name,
            "sha256": _sha256(model_path),
            "runtime_backend": "s100p-hbm",
        },
    }), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "traversable_surface_evidence": {
            "path": evidence_path.name,
            "sha256": _sha256(evidence_path),
        },
        "pose_samples": [
            {"timestamp_s": 0.0, "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
        ],
        "frames": [{
            "timestamp_s": 0.0,
            "traversable_mask": mask_path.name,
            "traversable_mask_sha256": _sha256(mask_path),
            "detections": [
                {"label": "litter", "score": 0.95, "bbox_xyxy": [400, 330, 500, 440]},
                {"label": "cone", "score": 0.95, "bbox_xyxy": [260, 330, 310, 440]},
            ],
        }],
    }), encoding="utf-8")
    processor = SequenceProcessor(camera, require_traversable_mask=True)
    records, _ = processor.process_manifest(
        str(manifest), str(tmp_path / "out"), create_plan=False
    )
    assert records[0]["traversable_surface"]["valid"] is True
    assert len(records[0]["surface_rejected"]) == 1
    assert [row["map_kind"] for row in records[0]["accepted"]] == ["static"]
    assert processor.traversable_surface_evidence["qualified"] is True


def test_required_sequence_mask_rejects_hash_mismatch(tmp_path: Path) -> None:
    camera = _camera()
    evidence_path = tmp_path / "evidence.json"
    model_path = tmp_path / "surface.hbm"
    model_path.write_bytes(b"surface-model")
    evidence_path.write_text(json.dumps({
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
            "path": model_path.name,
            "sha256": _sha256(model_path),
            "runtime_backend": "s100p-hbm",
        },
    }), encoding="utf-8")
    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.zeros((80, 100), dtype=np.uint8), mode="L").save(mask_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "traversable_surface_evidence": {
            "path": evidence_path.name, "sha256": _sha256(evidence_path),
        },
        "pose_samples": [{"timestamp_s": 0.0}],
        "frames": [{
            "timestamp_s": 0.0,
            "traversable_mask": mask_path.name,
            "traversable_mask_sha256": "0" * 64,
            "detections": [],
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        SequenceProcessor(camera, require_traversable_mask=True).process_manifest(
            str(tmp_path / "manifest.json"), str(tmp_path / "out"), create_plan=False
        )


def test_target_sequence_rejects_validation_only_semantic_surface_evidence(
    tmp_path: Path,
) -> None:
    evidence_path = tmp_path / "validation_evidence.json"
    evidence_path.write_text(json.dumps({
        "schema": "sanitation-traversable-surface-evidence/1",
        "evidence_scope": "target_vehicle",
        "qualified": True,
        "source_method": "semantic_model_validation",
        "validation_frames": 1000,
        "dataset_fingerprint_sha256": "1" * 64,
        "constraints_met": {
            "traversable_iou": True,
            "nontraversable_recall": True,
        },
    }), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "traversable_surface_evidence": {
            "path": evidence_path.name,
            "sha256": _sha256(evidence_path),
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="validation-only.*cannot authorize"):
        SequenceProcessor(
            _camera(), require_traversable_mask=True
        )._load_traversable_surface_evidence(manifest, manifest_path)
