from __future__ import annotations

from pathlib import Path

import pytest

from tools.train_ultralytics import find_dataset_report_path, validate_dataset_role_contract


REPORT = {"schema": "plitterstreet-candidate-detection-subset/1"}


def test_candidate_training_contract_accepts_only_safe_runtime_roles(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text(
        "names:\n  0: candidate_plastic\n  1: candidate_pile\n"
        "  2: candidate_face_mask\n  3: bin\n",
        encoding="utf-8",
    )
    validate_dataset_role_contract(data, REPORT)


def test_candidate_training_contract_rejects_direct_litter_role(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names:\n  0: litter\n  1: bin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="candidate dataset class roles"):
        validate_dataset_role_contract(data, REPORT)


def test_candidate_v2_training_contract_is_also_enforced(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names:\n  0: litter\n  1: bin\n", encoding="utf-8")
    with pytest.raises(ValueError, match="candidate dataset class roles"):
        validate_dataset_role_contract(
            data, {"schema": "plitterstreet-candidate-detection-subset/2"}
        )


ROADWORK_REPORT = {
    "schema": "roadwork-obstacle-yolo-dataset/1",
    "candidate_training_eligible": True,
    "target_vehicle_deployment_eligible": False,
    "motion_authorized": False,
}


def test_roadwork_training_contract_accepts_only_obstacle_roles(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text(
        "names:\n  0: static_obstacle\n  1: dynamic_obstacle\n",
        encoding="utf-8",
    )
    validate_dataset_role_contract(data, ROADWORK_REPORT)


def test_roadwork_training_contract_rejects_unsafe_or_ineligible_report(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text(
        "names:\n  0: static_obstacle\n  1: dynamic_obstacle\n",
        encoding="utf-8",
    )
    for update, message in (
        ({"candidate_training_eligible": False}, "not eligible"),
        ({"target_vehicle_deployment_eligible": True}, "cannot claim"),
        ({"motion_authorized": True}, "cannot authorize"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_dataset_role_contract(data, {**ROADWORK_REPORT, **update})


def test_lost_and_found_contract_accepts_research_only_role(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names:\n  0: road_hazard\n", encoding="utf-8")
    report = {
        "schema": "lost-and-found-yolo-conversion/1",
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    validate_dataset_role_contract(data, report)


def test_lost_and_found_contract_rejects_commercial_promotion(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names:\n  0: road_hazard\n", encoding="utf-8")
    report = {
        "schema": "lost-and-found-yolo-conversion/1",
        "commercial_training_or_deployment_eligible": True,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    with pytest.raises(ValueError, match="commercial eligibility"):
        validate_dataset_role_contract(data, report)


def test_training_report_discovery_supports_conversion_and_joint_reports(
    tmp_path: Path,
) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names: []\n", encoding="utf-8")
    conversion = tmp_path / "conversion_report.json"
    conversion.write_text("{}", encoding="utf-8")
    assert find_dataset_report_path(data) == conversion

    conversion.unlink()
    joint = tmp_path / "joint_report.json"
    joint.write_text("{}", encoding="utf-8")
    assert find_dataset_report_path(data) == joint


def test_training_report_discovery_rejects_ambiguity(tmp_path: Path) -> None:
    data = tmp_path / "dataset.yaml"
    data.write_text("names: []\n", encoding="utf-8")
    (tmp_path / "conversion_report.json").write_text("{}", encoding="utf-8")
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous training contract"):
        find_dataset_report_path(data)
