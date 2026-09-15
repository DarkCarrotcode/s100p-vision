from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

from sanitation_vision.cli import _planner_motion_kwargs
from sanitation_vision.deployment_evidence import canonical_sha256, sha256_file
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.speed_calibration import (
    analyze_speed_and_cleaning_trials,
    validate_target_motion_profile,
)
from tools.calibrate_motion_profile import main as calibrate_motion_profile_main


def rows() -> list[dict]:
    result = [
        {
            "type": "speed_step", "trial_id": f"speed-{index}",
            "initial_speed_mps": 1.2, "target_speed_mps": 0.45,
            "command_latency_s": 0.12 + index * 0.005,
            "achieved_deceleration_mps2": 0.75 + index * 0.01,
        }
        for index in range(10)
    ]
    materials = ("leaf", "paper", "plastic")
    conditions = ("dry_asphalt", "wet_asphalt")
    for setting, speed, collected in (("slow", 0.35, 120), ("fast", 0.55, 114)):
        for index in range(6):
            result.append({
                "type": "cleaning_trial", "trial_id": f"{setting}-{index}",
                "speed_setting_id": setting, "speed_mps": speed,
                "presented_items": 20, "collected_items": collected // 6,
                "material": materials[index % len(materials)],
                "surface_condition": conditions[index % len(conditions)],
            })
    return result


def write_report(tmp_path: Path) -> Path:
    source = tmp_path / "motion-trials.jsonl"
    source.write_text(
        "\n".join(json.dumps(row) for row in rows()) + "\n", encoding="utf-8",
    )
    report = analyze_speed_and_cleaning_trials(rows(), evidence_scope="target_vehicle")
    report["input"] = {"path": str(source), "sha256": sha256_file(source)}
    report["report_id"] = canonical_sha256(report)
    path = tmp_path / "motion.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_target_vehicle_report_selects_highest_qualified_cleaning_speed() -> None:
    report = analyze_speed_and_cleaning_trials(rows(), evidence_scope="target_vehicle")
    assert report["qualified"]
    assert report["planner_limits"]["cleaning_speed_mps"] == 0.55
    assert report["planner_limits"]["speed_command_latency_s"] > 0.15
    assert report["planner_limits"]["cautious_deceleration_mps2"] > 0.75


def test_synthetic_measurements_never_qualify() -> None:
    report = analyze_speed_and_cleaning_trials(rows(), evidence_scope="synthetic")
    assert not report["qualified"]
    assert report["planner_limits"] is None


def test_pickup_failure_rejects_fast_setting_but_keeps_slow_setting() -> None:
    measurements = rows()
    for row in measurements:
        if row.get("speed_setting_id") == "fast":
            row["collected_items"] = 15
    report = analyze_speed_and_cleaning_trials(measurements, evidence_scope="target_vehicle")
    assert report["qualified"]
    assert report["planner_limits"]["cleaning_speed_mps"] == 0.35


def test_pooled_success_cannot_hide_failed_material_surface_stratum() -> None:
    measurements = rows()
    fast = [row for row in measurements if row.get("speed_setting_id") == "fast"]
    for index, row in enumerate(fast):
        row["presented_items"] = 10 if index == 0 else 100
        row["collected_items"] = 0 if index == 0 else 100
    report = analyze_speed_and_cleaning_trials(measurements, evidence_scope="target_vehicle")
    fast_result = report["cleaning"]["speed_settings"][1]
    assert fast_result["pickup_rate"] > 0.95
    assert not fast_result["checks"]["material_surface_pickup_rate"]
    assert not fast_result["qualified"]
    assert report["planner_limits"]["cleaning_speed_mps"] == 0.35


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (("material", "plastic_1", "unsupported material"),
     ("surface_condition", "damp_road", "unsupported surface_condition")),
)
def test_cleaning_trial_vocabulary_is_controlled(field, value, message) -> None:
    measurements = rows()
    measurements[-1][field] = value
    with pytest.raises(ValueError, match=message):
        analyze_speed_and_cleaning_trials(measurements, evidence_scope="target_vehicle")


def test_duplicate_trial_id_is_rejected() -> None:
    measurements = rows()
    measurements[-1]["trial_id"] = measurements[0]["trial_id"]
    with pytest.raises(ValueError, match="duplicate trial_id"):
        analyze_speed_and_cleaning_trials(measurements, evidence_scope="target_vehicle")


def test_cli_loads_qualified_limits_and_binds_provenance(tmp_path) -> None:
    path = write_report(tmp_path)
    kwargs = _planner_motion_kwargs(Namespace(
        motion_profile_limits=str(path), allow_unqualified_motion_profile=False,
    ))
    assert kwargs["cleaning_speed_mps"] == 0.55
    assert kwargs["speed_profile_provenance"]["qualified"]
    grid = SemanticOccupancyGrid(GridConfig(width_m=2, height_m=2, resolution_m=0.1))
    profile = EnergyAwarePlanner(grid, PlannerConfig(**kwargs))._speed_profile_dict()
    assert profile["qualified_for_target_vehicle"]


def test_report_mutation_is_rejected_even_with_recomputed_content_id(tmp_path) -> None:
    path = write_report(tmp_path)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["planner_limits"]["cleaning_speed_mps"] = 0.80
    report["report_id"] = canonical_sha256({
        key: value for key, value in report.items() if key != "report_id"
    })
    with pytest.raises(ValueError, match="differs from source evidence"):
        validate_target_motion_profile(report, report_path=path)


def test_target_cli_rejects_weakened_gate(tmp_path, monkeypatch) -> None:
    source = tmp_path / "motion-trials.jsonl"
    source.write_text(
        "\n".join(json.dumps(row) for row in rows()) + "\n", encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [
        "calibrate_motion_profile.py",
        "--input", str(source),
        "--output", str(tmp_path / "report.json"),
        "--evidence-scope", "target_vehicle",
        "--minimum-cleaning-trials-per-speed", "5",
    ])
    with pytest.raises(ValueError, match="weaker than production"):
        calibrate_motion_profile_main()


def test_target_cli_writes_replayable_content_addressed_report(tmp_path, monkeypatch) -> None:
    source = tmp_path / "motion-trials.jsonl"
    source.write_text(
        "\n".join(json.dumps(row) for row in rows()) + "\n", encoding="utf-8",
    )
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "calibrate_motion_profile.py",
        "--input", str(source),
        "--output", str(output),
        "--evidence-scope", "target_vehicle",
    ])
    with pytest.raises(SystemExit) as stopped:
        calibrate_motion_profile_main()
    assert stopped.value.code == 0
    validated = validate_target_motion_profile(
        json.loads(output.read_text(encoding="utf-8")), report_path=output,
    )
    assert validated["planner_limits"]["cleaning_speed_mps"] == 0.55


def test_cli_requires_report_unless_smoke_override() -> None:
    args = Namespace(
        motion_profile_limits=None, allow_unqualified_motion_profile=False,
        cleaning_speed=0.45, cautious_deceleration=0.8, speed_command_latency=0.15,
    )
    with pytest.raises(ValueError, match="qualified --motion-profile-limits"):
        _planner_motion_kwargs(args)
    args.allow_unqualified_motion_profile = True
    kwargs = _planner_motion_kwargs(args)
    assert not kwargs["speed_profile_provenance"]["qualified"]
