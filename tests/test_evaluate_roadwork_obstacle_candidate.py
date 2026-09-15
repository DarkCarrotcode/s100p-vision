from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.evaluate_roadwork_obstacle_candidate import validate_candidate_contract


def _write_contract(root: Path) -> Path:
    root.mkdir()
    yaml = root / "dataset.yaml"
    yaml.write_text("names:\n  0: static_obstacle\n  1: dynamic_obstacle\n", encoding="utf-8")
    report = {
        "schema": "roadwork-obstacle-yolo-dataset/1",
        "classes": ["static_obstacle", "dynamic_obstacle"],
        "cross_split": {"image_sha256_overlap": 0, "source_group_overlap": 0},
        "candidate_training_eligible": True,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    (root / "conversion_report.json").write_text(json.dumps(report), encoding="utf-8")
    return yaml


def test_candidate_contract_accepts_only_group_isolated_non_deployment_data(tmp_path: Path) -> None:
    yaml = _write_contract(tmp_path / "data")
    path, report = validate_candidate_contract(yaml)
    assert path.name == "conversion_report.json"
    assert report["candidate_training_eligible"] is True


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("candidate_training_eligible", False, "not structurally eligible"),
        ("target_vehicle_deployment_eligible", True, "must not claim"),
        ("motion_authorized", True, "never authorize motion"),
    ],
)
def test_candidate_contract_fails_closed_on_privilege_escalation(
    tmp_path: Path, field: str, value: bool, match: str
) -> None:
    yaml = _write_contract(tmp_path / "data")
    report_path = yaml.parent / "conversion_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report[field] = value
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        validate_candidate_contract(yaml)
