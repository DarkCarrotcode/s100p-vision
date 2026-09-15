from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.evaluate_vehicle_acceptance import verify_release_provenance
from tools.prepare_vehicle_video import sha256_file


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def build_release(tmp_path: Path) -> tuple[dict, dict, dict, Path, Path, Path, Path, dict, dict]:
    capture = {
        "dataset_fingerprint_sha256": "fp",
        "frames": [{"image_id": "a", "sha256": "image-hash"}],
    }
    truth = {
        "info": {"capture_dataset_fingerprint_sha256": "fp", "split": "test"},
        "categories": [], "images": [], "annotations": [],
    }
    frozen = {
        "dataset_fingerprint_sha256": "fp",
        "frames": [{"image_id": "a", "image_sha256": "image-hash"}],
    }
    capture_path = tmp_path / "capture.json"
    truth_path = tmp_path / "ground_truth_test.json"
    frozen_path = tmp_path / "frozen_test.json"
    thresholds_path = tmp_path / "thresholds.json"
    lock_path = tmp_path / "dataset_lock.json"
    write_json(capture_path, capture)
    write_json(truth_path, truth)
    write_json(frozen_path, frozen)
    runtime_contract = {
        "schema": "sanitation-s100p-hbm-runtime-contract/1",
        "model_name": "fixture",
    }
    runtime_contract_sha256 = hashlib.sha256(
        json.dumps(
            runtime_contract,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    model_provenance = {
        role: {
            "sha256": character * 64,
            "runtime_backend": "s100p-hbm",
            "runtime_contract": runtime_contract,
            "runtime_contract_sha256": runtime_contract_sha256,
        }
        for role, character in (
            ("litter_search", "1"),
            ("leaf_coverage", "2"),
            ("obstacle_semantic", "3"),
        )
    }
    thresholds = {
        "schema": "sanitation-frozen-thresholds/1",
        "selection_split": "val",
        "dataset_fingerprint_sha256": "fp",
        "classes": {
            "litter": 0.1,
            "leaf": 0.1,
            "static_obstacle": 0.2,
            "dynamic_obstacle": 0.2,
        },
        "constraints_met": {
            "litter": True,
            "leaf": True,
            "static_obstacle": True,
            "dynamic_obstacle": True,
        },
        "validation_frames": 10,
        "model_provenance": model_provenance,
    }
    write_json(thresholds_path, thresholds)
    prediction = {
        "info": {
            "capture_dataset_fingerprint_sha256": "fp",
            "thresholds_sha256": sha256_file(thresholds_path),
            "thresholds": thresholds["classes"],
            "model_provenance": json.loads(json.dumps(model_provenance)),
        }
    }
    lock = {
        "schema": "sanitation-reviewed-yolo-release/2",
        "review_signoff_schema": "sanitation-review-signoff/2",
        "reviewed_coco_canonical_sha256": "a" * 64,
        "capture_dataset_fingerprint_sha256": "fp",
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path),
            "reviewed_coco": "other",
            "review_signoff": "sealed-signoff",
        },
        "artifact_hashes": {
            "ground_truth_test.json": sha256_file(truth_path),
            "frozen_test.json": sha256_file(frozen_path),
        },
    }
    write_json(lock_path, lock)
    return (
        capture, truth, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    )


def test_provenance_accepts_sealed_split_truth_artifact(tmp_path: Path) -> None:
    (
        capture, _, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    ) = build_release(tmp_path)
    valid, reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=truth_path,
        frozen_test_path=frozen_path,
        dataset_lock_path=tmp_path / "dataset_lock.json",
        capture=capture,
        prediction_coco=prediction,
        frozen_test=frozen,
        thresholds_payload=thresholds,
        thresholds_path=thresholds_path,
        required_runtime_backend="s100p-hbm",
    )
    assert valid
    assert reasons == []


def test_provenance_rejects_truth_changed_after_dataset_lock(tmp_path: Path) -> None:
    (
        capture, truth, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    ) = build_release(tmp_path)
    truth["annotations"] = [{"id": "changed"}]
    write_json(truth_path, truth)
    valid, reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=truth_path,
        frozen_test_path=frozen_path,
        dataset_lock_path=tmp_path / "dataset_lock.json",
        capture=capture,
        prediction_coco=prediction,
        frozen_test=frozen,
        thresholds_payload=thresholds,
        thresholds_path=thresholds_path,
    )
    assert not valid
    assert any("not sealed" in reason for reason in reasons)


def test_provenance_rejects_legacy_or_unbound_dataset_lock(tmp_path: Path) -> None:
    (
        capture, _, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    ) = build_release(tmp_path)
    lock_path = tmp_path / "dataset_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock["schema"] = "sanitation-reviewed-yolo-release/1"
    lock.pop("reviewed_coco_canonical_sha256")
    lock["inputs_sha256"].pop("review_signoff")
    write_json(lock_path, lock)
    valid, reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=truth_path,
        frozen_test_path=frozen_path,
        dataset_lock_path=lock_path,
        capture=capture,
        prediction_coco=prediction,
        frozen_test=frozen,
        thresholds_payload=thresholds,
        thresholds_path=thresholds_path,
    )
    assert not valid
    assert "unsupported dataset lock schema" in reasons
    assert "dataset lock lacks the reviewed COCO canonical digest" in reasons
    assert "dataset lock does not seal a review signoff file" in reasons


def test_provenance_rejects_test_model_or_backend_different_from_validation(
    tmp_path: Path,
) -> None:
    (
        capture, _, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    ) = build_release(tmp_path)
    prediction["info"]["model_provenance"]["leaf_coverage"] = {
        "sha256": "9" * 64,
        "runtime_backend": "ultralytics",
    }
    valid, reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=truth_path,
        frozen_test_path=frozen_path,
        dataset_lock_path=tmp_path / "dataset_lock.json",
        capture=capture,
        prediction_coco=prediction,
        frozen_test=frozen,
        thresholds_payload=thresholds,
        thresholds_path=thresholds_path,
        required_runtime_backend="s100p-hbm",
    )
    assert not valid
    assert any("model hash differs" in reason for reason in reasons)
    assert any("runtime backend differs" in reason for reason in reasons)


def test_provenance_rejects_tampered_test_hbm_runtime_contract(tmp_path: Path) -> None:
    (
        capture, _, frozen, capture_path, truth_path, frozen_path,
        thresholds_path, thresholds, prediction,
    ) = build_release(tmp_path)
    prediction["info"]["model_provenance"]["litter_search"][
        "runtime_contract"
    ]["model_name"] = "tampered"
    valid, reasons = verify_release_provenance(
        capture_path=capture_path,
        ground_truth_path=truth_path,
        frozen_test_path=frozen_path,
        dataset_lock_path=tmp_path / "dataset_lock.json",
        capture=capture,
        prediction_coco=prediction,
        frozen_test=frozen,
        thresholds_payload=thresholds,
        thresholds_path=thresholds_path,
        required_runtime_backend="s100p-hbm",
    )
    assert not valid
    assert any("test HBM runtime contract hash is invalid" in reason for reason in reasons)
