from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from tools.audit_leaf_yolo_dataset import audit_dataset, parse_yolo_polygons


ROOT = Path(__file__).resolve().parents[1]


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "data.yaml").parent.mkdir(parents=True)
    (root / "data.yaml").write_text("names: ['fallen-leaves']\n", encoding="utf-8")
    colors = {"train": (80, 80, 80), "valid": (100, 80, 80), "test": (80, 100, 80)}
    for split, color in colors.items():
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        Image.new("RGB", (32, 24), color).save(image_dir / f"{split}.jpg")
        (label_dir / f"{split}.txt").write_text(
            "0 0.10 0.10 0.80 0.10 0.80 0.80 0.10 0.80\n", encoding="utf-8"
        )
    return root


def _qualified_alignment(tmp_path: Path) -> tuple[Path, Path]:
    source = ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json"
    target = tmp_path / source.name
    target.write_bytes(source.read_bytes())
    alignment = {
        "schema": "dataset-semantic-alignment/1",
        "dataset": {
            "name": "fixture",
            "homepage": "https://example.org/data",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "source_class": {
            "name": "fallen-leaves",
            "definition": "Detached fallen leaves on sweepable ground.",
            "annotation_type": "instance_mask",
            "evidence_urls": ["https://example.org/guide"],
        },
        "target": {
            "role": "leaf",
            "ontology_path": target.name,
            "ontology_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        "requested_uses": ["leaf_coverage_segmentation"],
        "review": {
            "decision": "qualified",
            "reviewed_at": "2026-09-06T18:30:00+08:00",
            "reviewer": "fixture reviewer",
            "rationale": "Definitions and polygon annotation use match.",
            "qualified_uses": ["leaf_coverage_segmentation"],
        },
    }
    alignment_path = tmp_path / "alignment.json"
    alignment_path.write_text(json.dumps(alignment), encoding="utf-8")
    return target, alignment_path


def test_audit_emits_hash_lock_and_review_sheets(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    target, alignment = _qualified_alignment(tmp_path)
    output = tmp_path / "audit"
    report = audit_dataset(
        dataset,
        target_ontology=target,
        alignment=alignment,
        expected_class="fallen-leaves",
        review_images_per_split=1,
        output=output,
    )
    assert report["training_eligible"] is True
    assert report["totals"] == {"images": 3, "instances": 3, "empty_images": 0}
    assert len(report["manifest_sha256"]) == 64
    assert (output / "report.json").is_file()
    assert all((output / "review" / f"{split}.jpg").is_file() for split in ("train", "validation", "test"))


def test_pending_alignment_is_auditable_but_not_training_eligible(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    report = audit_dataset(
        dataset,
        target_ontology=ROOT / "configs" / "ontology" / "sanitation_leaf_v1.json",
        alignment=ROOT / "configs" / "ontology" / "roboflow_kwonyongjae_fallen_leaves_alignment.json",
        expected_class="fallen-leaves",
        review_images_per_split=0,
        output=tmp_path / "audit",
    )
    assert report["training_eligible"] is False
    assert report["semantic_alignment"]["decision"] == "pending"


def test_cross_split_duplicate_image_is_rejected(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    (dataset / "test" / "images" / "test.jpg").write_bytes(
        (dataset / "train" / "images" / "train.jpg").read_bytes()
    )
    target, alignment = _qualified_alignment(tmp_path)
    with pytest.raises(ValueError, match="crosses splits"):
        audit_dataset(
            dataset,
            target_ontology=target,
            alignment=alignment,
            expected_class="fallen-leaves",
            review_images_per_split=0,
            output=tmp_path / "audit",
        )


@pytest.mark.parametrize(
    "row",
    [
        "1 0.1 0.1 0.8 0.1 0.8 0.8",
        "0 -0.1 0.1 0.8 0.1 0.8 0.8",
        "0 0.1 0.1 0.2 0.2 0.3 0.3",
        "0 0.1 0.1 0.8 0.1 0.8",
    ],
)
def test_invalid_segmentation_rows_fail_closed(tmp_path: Path, row: str) -> None:
    label = tmp_path / "label.txt"
    label.write_text(row + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_yolo_polygons(label)
