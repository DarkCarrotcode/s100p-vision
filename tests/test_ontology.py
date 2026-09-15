from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sanitation_vision.ontology import validate_alignment, validate_target_ontology


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _qualified_fixture(tmp_path: Path) -> tuple[Path, Path]:
    source_target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    target = tmp_path / source_target.name
    target.write_bytes(source_target.read_bytes())
    alignment = {
        "schema": "dataset-semantic-alignment/1",
        "dataset": {
            "name": "Target vehicle leaves",
            "homepage": "https://example.org/dataset",
            "license": "project-controlled",
            "license_url": "https://example.org/license",
        },
        "source_class": {
            "name": "leaf",
            "definition": "Detached fallen leaves lying on the sweepable road surface.",
            "annotation_type": "semantic_mask",
            "evidence_urls": ["https://example.org/annotation-guide"],
        },
        "target": {
            "role": "leaf",
            "ontology_path": target.name,
            "ontology_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        "requested_uses": ["leaf_coverage_segmentation"],
        "review": {
            "decision": "qualified",
            "reviewed_at": "2026-09-06T18:00:00+08:00",
            "reviewer": "test reviewer",
            "rationale": "Source and target definitions match and masks cover the ground target.",
            "qualified_uses": ["leaf_coverage_segmentation"],
        },
    }
    alignment_path = tmp_path / "alignment.json"
    _write_json(alignment_path, alignment)
    return target, alignment_path


def test_target_leaf_ontology_is_well_formed() -> None:
    target = json.loads(
        (ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert validate_target_ontology(target) == []


def test_target_obstacle_ontologies_are_well_formed() -> None:
    for name in (
        "sanitation_static_obstacle_v1.json",
        "sanitation_dynamic_obstacle_v1.json",
    ):
        target = json.loads(
            (ROOT / "configs" / "ontology" / name).read_text(encoding="utf-8")
        )
        assert validate_target_ontology(target) == []


def test_roadwork_obstacle_sources_remain_pending_until_image_audit() -> None:
    cases = (
        (
            "sanitation_static_obstacle_v1.json",
            "roadwork_static_obstacle_alignment.json",
            "static_obstacle",
        ),
        (
            "sanitation_dynamic_obstacle_v1.json",
            "roadwork_dynamic_obstacle_alignment.json",
            "dynamic_obstacle",
        ),
    )
    for target_name, alignment_name, role in cases:
        report = validate_alignment(
            ROOT / "configs" / "ontology" / target_name,
            ROOT / "configs" / "ontology" / alignment_name,
            required_use="cross_domain_obstacle_pretraining",
        )
        assert report["qualified"] is False
        assert report["decision"] == "pending"
        assert report["target_role"] == role
        assert report["source_annotation_type"] == "instance_mask"


def test_goose_is_qualified_only_for_fallen_leaf_patch_pretraining() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = ROOT / "configs" / "ontology" / "goose_leaves_alignment.json"
    report = validate_alignment(
        target, alignment, required_use="fallen_leaf_patch_pretraining"
    )
    assert report["qualified"] is True
    assert report["decision"] == "qualified"
    assert report["reasons"] == []


def test_goose_patch_pretraining_does_not_qualify_release_leaf_coverage() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = ROOT / "configs" / "ontology" / "goose_leaves_alignment.json"
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert report["decision"] == "qualified"
    assert any("absent from requested_uses" in reason for reason in report["reasons"])


def test_pending_roboflow_source_cannot_pass_release_gate() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = (
        ROOT
        / "configs"
        / "ontology"
        / "roboflow_kwonyongjae_fallen_leaves_alignment.json"
    )
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert report["decision"] == "pending"
    assert report["source_annotation_type"] == "instance_mask"
    assert any("not 'qualified'" in reason for reason in report["reasons"])


def test_fallen_leaf218_repository_without_dataset_remains_pending() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = ROOT / "configs" / "ontology" / "fallen_leaf218_alignment.json"
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert report["decision"] == "pending"
    assert report["source_annotation_type"] == "instance_mask"
    assert any("not 'qualified'" in reason for reason in report["reasons"])


def test_rdic_rdoc_paper_only_source_remains_pending() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = ROOT / "configs" / "ontology" / "rdic_rdoc_leaves_alignment.json"
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert report["decision"] == "pending"
    assert report["source_annotation_type"] == "semantic_mask"
    assert any("not 'qualified'" in reason for reason in report["reasons"])


def test_detect_leaves_botanical_masks_are_rejected_for_road_leaf_role() -> None:
    target = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    alignment = (
        ROOT
        / "configs"
        / "ontology"
        / "detect_leaves_botanical_alignment.json"
    )
    report = validate_alignment(
        target,
        alignment,
        required_use="leaf_coverage_segmentation",
    )
    assert report["qualified"] is False
    assert report["decision"] == "rejected"
    assert report["source_annotation_type"] == "instance_mask"
    assert any("not 'qualified'" in reason for reason in report["reasons"])


def test_qualified_source_passes_exact_use_and_target_hash(tmp_path: Path) -> None:
    target, alignment = _qualified_fixture(tmp_path)
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is True
    assert report["reasons"] == []


def test_wrong_target_hash_fails_closed(tmp_path: Path) -> None:
    target, alignment = _qualified_fixture(tmp_path)
    value = json.loads(alignment.read_text(encoding="utf-8"))
    value["target"]["ontology_sha256"] = "0" * 64
    _write_json(alignment, value)
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert any("SHA-256" in reason for reason in report["reasons"])


def test_box_annotations_cannot_qualify_coverage_segmentation(tmp_path: Path) -> None:
    target, alignment = _qualified_fixture(tmp_path)
    value = json.loads(alignment.read_text(encoding="utf-8"))
    value["source_class"]["annotation_type"] = "box"
    _write_json(alignment, value)
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert any("cannot support" in reason for reason in report["reasons"])


def test_review_timestamp_requires_timezone(tmp_path: Path) -> None:
    target, alignment = _qualified_fixture(tmp_path)
    value = json.loads(alignment.read_text(encoding="utf-8"))
    value["review"]["reviewed_at"] = "2026-09-06T18:00:00"
    _write_json(alignment, value)
    report = validate_alignment(target, alignment, required_use="leaf_coverage_segmentation")
    assert report["qualified"] is False
    assert any("timezone" in reason for reason in report["reasons"])
