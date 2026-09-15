from __future__ import annotations

import json
import sys

import pytest

from sanitation_vision.motion_safety import analyze_motion_safety_trials
from tools.analyze_motion_safety_trials import main as motion_main


def rows(*, stop_distance: float = 0.35) -> list[dict]:
    result = []
    for index in range(100):
        x = index * 0.1
        result.append({
            "type": "localization", "sample_id": f"loc-{index}",
            "reference_xy_m": [x, 0.0], "estimate_xy_m": [x + 0.03, 0.04],
        })
        result.append({
            "type": "tracking", "sample_id": f"track-{index}", "run_id": f"run-{index % 5}",
            "reference_segment_xy_m": [[0.0, 0.0], [20.0, 0.0]],
            "actual_xy_m": [x, 0.06],
        })
    for index in range(10):
        result.append({
            "type": "dynamic_response", "trial_id": f"stop-{index}",
            "maximum_dynamic_obstacle_speed_mps": 1.5,
            "obstacle_age_s": 0.18,
            "reaction_time_s": 0.12,
            "braking_time_s": 0.30,
            "vehicle_stop_distance_m": stop_distance,
        })
    return result


def test_target_vehicle_measurements_produce_three_qualified_reports() -> None:
    reports = analyze_motion_safety_trials(rows(), evidence_scope="target_vehicle")
    assert all(report["qualified"] for report in reports.values())
    assert reports["localization"]["position_error_m"]["p95"] == pytest.approx(0.05)
    assert reports["tracking"]["cross_track_error_m"]["p95"] == pytest.approx(0.06)
    assert reports["dynamic_response"]["vehicle_stop_distance_m"]["p95"] == pytest.approx(0.35)


def test_synthetic_measurements_never_qualify_for_target_vehicle() -> None:
    reports = analyze_motion_safety_trials(rows(), evidence_scope="synthetic")
    assert not any(report["qualified"] for report in reports.values())
    assert all(not report["checks"]["target_vehicle_evidence"] for report in reports.values())


def test_excessive_stop_distance_fails_dynamic_response_only() -> None:
    reports = analyze_motion_safety_trials(rows(stop_distance=1.0), evidence_scope="target_vehicle")
    assert reports["localization"]["qualified"]
    assert reports["tracking"]["qualified"]
    assert not reports["dynamic_response"]["qualified"]
    assert not reports["dynamic_response"]["checks"]["vehicle_stop_distance_p95"]


def test_duplicate_measurement_identifier_is_rejected() -> None:
    duplicated = rows()
    duplicated.append(dict(duplicated[0]))
    with pytest.raises(ValueError, match="duplicate localization"):
        analyze_motion_safety_trials(duplicated, evidence_scope="target_vehicle")


def test_cli_outputs_hashed_immutable_reports(tmp_path, monkeypatch) -> None:
    source = tmp_path / "measurements.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows()), encoding="utf-8")
    output = tmp_path / "reports-v1"
    monkeypatch.setattr(sys, "argv", [
        "analyze_motion_safety_trials.py", "--input", str(source),
        "--output", str(output), "--evidence-scope", "target_vehicle",
    ])
    with pytest.raises(SystemExit) as completed:
        motion_main()
    assert completed.value.code == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["qualified"]
    assert len(summary["input_sha256"]) == 64
    assert (output / "localization.json").exists()
    assert (output / "tracking.json").exists()
    assert (output / "dynamic_response.json").exists()
    with pytest.raises(FileExistsError, match="immutable"):
        motion_main()

