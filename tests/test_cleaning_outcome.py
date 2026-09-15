from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

from sanitation_vision.cleaning_outcome import (
    analyze_cleaning_outcome,
    validate_cleaning_outcome,
)
from tools.build_cleaning_outcome import main as build_outcome


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def coco(path: Path, *, count: int, materials: tuple[str, ...] = ("plastic",)) -> None:
    annotations = []
    for index in range(count):
        x = 5 + (index % 5) * 30
        y = 5 + (index // 5) * 30
        annotations.append({
            "id": index + 1,
            "image_id": 1,
            "category_id": 1,
            "iscrowd": 0,
            "attributes": {"material": materials[index % len(materials)]},
            "segmentation": [[x, y, x + 8, y, x + 8, y + 8, x, y + 8]],
        })
    write_json(path, {
        "images": [{"id": 1, "file_name": "audit.png", "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "litter"}],
        "annotations": annotations,
    })


def metadata(trial_id: str = "pair-01-candidate") -> dict:
    return {
        "schema": "sanitation-cleaning-audit-metadata/1",
        "trial_id": trial_id,
        "layout_id": "fixed-layout-01",
        "camera_pose_id": "fixed-tripod-pose-01",
        "surface_condition": "dry_asphalt",
        "trial_operator_name": "vehicle-test-operator",
        "reviewer_name": "independent-reviewer",
        "reviewed_at": "2026-04-03T10:00:00+08:00",
        "before_captured_at": "2026-04-03T09:00:00+08:00",
        "after_captured_at": "2026-04-03T09:10:00+08:00",
        "independent_reviewer": True,
        "fixed_scene_no_new_litter": True,
    }


def fixture(tmp_path: Path, *, before_count: int = 10, after_count: int = 0):
    before_image = tmp_path / "before.png"
    after_image = tmp_path / "after.png"
    Image.new("RGB", (200, 200), (40, 40, 40)).save(before_image)
    Image.new("RGB", (200, 200), (41, 40, 40)).save(after_image)
    before_coco = tmp_path / "before.json"
    after_coco = tmp_path / "after.json"
    coco(before_coco, count=before_count)
    coco(after_coco, count=after_count)
    meta = tmp_path / "metadata.json"
    write_json(meta, metadata())
    return before_image, before_coco, after_image, after_coco, meta


def test_ten_discrete_items_all_removed_qualifies(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    report = analyze_cleaning_outcome(
        paths[0], paths[1], paths[2], paths[3],
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    assert report["qualified"]
    assert report["litter_coverage"] == 1.0
    assert report["before"]["litter_instances"] == 10
    assert report["after"]["litter_instances"] == 0


def test_too_few_items_cannot_qualify(tmp_path: Path) -> None:
    paths = fixture(tmp_path, before_count=9)
    report = analyze_cleaning_outcome(
        paths[0], paths[1], paths[2], paths[3],
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    assert not report["qualified"]
    assert not report["checks"]["discrete_litter_support"]


def test_ninety_percent_recovery_fails_95_percent_gate(tmp_path: Path) -> None:
    paths = fixture(tmp_path, before_count=10, after_count=1)
    report = analyze_cleaning_outcome(
        paths[0], paths[1], paths[2], paths[3],
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    assert report["litter_coverage"] == pytest.approx(0.9)
    assert not report["checks"]["minimum_recovery"]


def test_leaf_union_pixels_support_physical_recovery(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    leaf_base = {
        "images": [{"id": 1, "file_name": "audit.png", "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    write_json(paths[1], {
        **leaf_base,
        "annotations": [{
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "iscrowd": 0,
            "attributes": {"material": "leaf"},
            "segmentation": [[10, 10, 160, 10, 160, 160, 10, 160]],
        }],
    })
    write_json(paths[3], {**leaf_base, "annotations": []})
    report = analyze_cleaning_outcome(
        paths[0], paths[1], paths[2], paths[3],
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    assert report["before"]["leaf_pixels"] >= 10000
    assert report["recovery"]["leaf"] == 1.0
    assert report["qualified"]


def test_self_intersecting_audit_polygon_is_rejected(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    payload = json.loads(paths[1].read_text(encoding="utf-8"))
    payload["annotations"][0]["segmentation"] = [[10, 10, 60, 60, 10, 60, 60, 10]]
    write_json(paths[1], payload)
    with pytest.raises(ValueError, match="self-intersects"):
        analyze_cleaning_outcome(
            paths[0], paths[1], paths[2], paths[3],
            json.loads(paths[4].read_text(encoding="utf-8")),
        )


def test_reviewer_must_differ_from_trial_operator(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    meta = json.loads(paths[4].read_text(encoding="utf-8"))
    meta["reviewer_name"] = " VEHICLE-TEST-OPERATOR "
    with pytest.raises(ValueError, match="must differ"):
        analyze_cleaning_outcome(paths[0], paths[1], paths[2], paths[3], meta)


def test_review_cannot_predate_after_image(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    meta = json.loads(paths[4].read_text(encoding="utf-8"))
    meta["reviewed_at"] = "2026-04-03T09:09:59+08:00"
    with pytest.raises(ValueError, match="review must occur after"):
        analyze_cleaning_outcome(paths[0], paths[1], paths[2], paths[3], meta)


def test_weak_material_cannot_hide_behind_95_percent_overall_recovery(
    tmp_path: Path,
) -> None:
    paths = fixture(tmp_path, before_count=20, after_count=1)
    before = json.loads(paths[1].read_text(encoding="utf-8"))
    before["annotations"][-1]["attributes"]["material"] = "paper"
    write_json(paths[1], before)
    after = json.loads(paths[3].read_text(encoding="utf-8"))
    after["annotations"][0]["attributes"]["material"] = "paper"
    write_json(paths[3], after)
    report = analyze_cleaning_outcome(
        paths[0], paths[1], paths[2], paths[3],
        json.loads(paths[4].read_text(encoding="utf-8")),
    )
    assert report["recovery"]["discrete_litter"] == pytest.approx(0.95)
    assert report["material_recovery"]["litter:plastic"] == 1.0
    assert report["material_recovery"]["litter:paper"] == 0.0
    assert not report["checks"]["per_material_minimum_recovery"]
    assert not report["qualified"]


def test_material_aliases_cannot_fake_diversity(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    before = json.loads(paths[1].read_text(encoding="utf-8"))
    before["annotations"][0]["attributes"]["material"] = "plastic_batch_2"
    write_json(paths[1], before)
    with pytest.raises(ValueError, match="unsupported material"):
        analyze_cleaning_outcome(
            paths[0], paths[1], paths[2], paths[3],
            json.loads(paths[4].read_text(encoding="utf-8")),
        )


def test_surface_condition_aliases_cannot_fake_diversity(tmp_path: Path) -> None:
    paths = fixture(tmp_path)
    meta = json.loads(paths[4].read_text(encoding="utf-8"))
    meta["surface_condition"] = "asphalt_run_2"
    with pytest.raises(ValueError, match="unsupported surface_condition"):
        analyze_cleaning_outcome(paths[0], paths[1], paths[2], paths[3], meta)


def test_tool_receipt_recomputes_and_detects_image_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = fixture(tmp_path)
    output = tmp_path / "outcome.json"
    monkeypatch.setattr(sys, "argv", [
        "build_cleaning_outcome.py",
        "--before-image", str(paths[0]),
        "--before-coco", str(paths[1]),
        "--after-image", str(paths[2]),
        "--after-coco", str(paths[3]),
        "--metadata", str(paths[4]),
        "--output", str(output),
    ])
    with pytest.raises(SystemExit) as stopped:
        build_outcome()
    assert stopped.value.code == 0
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    evidence = validate_cleaning_outcome(
        {"path": str(output), "sha256": digest},
        expected_trial_id="pair-01-candidate",
        expected_layout_id="fixed-layout-01",
    )
    assert evidence["litter_coverage"] == 1.0
    Image.new("RGB", (200, 200), (99, 99, 99)).save(paths[2])
    with pytest.raises(ValueError, match="after_image"):
        validate_cleaning_outcome(
            {"path": str(output), "sha256": digest},
            expected_trial_id="pair-01-candidate",
            expected_layout_id="fixed-layout-01",
        )
