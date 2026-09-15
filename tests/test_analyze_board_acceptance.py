from __future__ import annotations

import pytest

from tools.analyze_board_acceptance import build_report, percentile, summarize_mode


GATES = {
    "max_p99_ms": 100.0,
    "min_fps": 15.0,
    "max_drop_rate": 0.05,
    "max_temperature_c": 85.0,
    "max_vision_memory_mb": 1024.0,
    "min_duration_s": 1.0,
    "min_vision_events": 30.0,
    "mode_d_min_duration_s": 2.0,
    "max_memory_growth_mb_per_hour": 50.0,
    "max_fault_response_ms": 1000.0,
    "max_concurrent_p99_regression_ms": 25.0,
    "max_frame_age_ms": 200.0,
    "max_obstacle_age_ms": 250.0,
    "max_pose_age_ms": 150.0,
    "max_frame_queue_depth": 1.0,
}


def vision_event(mode: str, timestamp_s: float, **overrides) -> dict:
    row = {
        "mode": mode,
        "type": "vision",
        "timestamp_s": timestamp_s,
        "end_to_end_ms": 50,
        "dropped": False,
        "frame_age_ms": 50,
        "obstacle_age_ms": 50,
        "pose_age_ms": 50,
        "queue_depth": 1,
        "scheduler_mode": "nominal",
        "motion_authorized": True,
        "published": True,
    }
    row.update(overrides)
    return row


def test_percentile_uses_nearest_observation() -> None:
    assert percentile([1, 2, 3, 4], 0.95) == 4
    assert percentile([], 0.5) is None


def test_acceptance_mode_summarizes_latency_energy_and_llm() -> None:
    events = []
    for index in range(31):
        events.append(vision_event("C", index / 20))
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "power_w": 20, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5, "power_w": 20, "temperature_c": 65, "vision_memory_mb": 320},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", GATES)
    assert report["passed"]
    assert report["vision"]["effective_fps"] == pytest.approx(20.0)
    assert report["system"]["energy_wh"] == pytest.approx(20 * 1.5 / 3600)
    assert report["llm"]["tps_mean"] == 24


def test_nonpositive_qwen_tps_does_not_count_as_generation() -> None:
    events = [vision_event("C", index / 20) for index in range(31)]
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0,
         "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5,
         "temperature_c": 61, "vision_memory_mb": 301},
        {"mode": "C", "type": "llm", "tps": 0, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", GATES)
    assert not report["checks"]["llm_generation_telemetry"]


def test_out_of_range_utilization_does_not_count_as_resource_telemetry() -> None:
    events = [vision_event("A", index / 20) for index in range(31)]
    events += [
        {"mode": "A", "type": "system", "timestamp_s": 0,
         "temperature_c": 60, "vision_memory_mb": 300,
         "cpu_utilization_pct": 120, "bpu_utilization_pct": 50,
         "ddr_bandwidth_mb_s": 1000},
        {"mode": "A", "type": "system", "timestamp_s": 1.5,
         "temperature_c": 61, "vision_memory_mb": 301},
    ]
    report = summarize_mode(events, "A", GATES)
    assert not report["checks"]["resource_utilization_telemetry"]


def test_missing_system_telemetry_fails_instead_of_silently_passing() -> None:
    report = summarize_mode(
        [vision_event("A", 0, end_to_end_ms=10)],
        "A", GATES,
    )
    assert not report["passed"]
    assert not report["checks"]["temperature_c"]


def test_short_demo_can_only_pass_as_smoke() -> None:
    events = []
    for index in range(5):
        events.append(vision_event("C", index / 20))
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "power_w": 20, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 0.2, "power_w": 20, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    assert summarize_mode(events, "C", GATES, "smoke")["passed"]
    assert not summarize_mode(events, "C", GATES, "acceptance")["passed"]


def test_fault_mode_requires_all_faults_and_safe_response() -> None:
    events = []
    for index in range(31):
        events.append(vision_event("E", index / 20))
    events += [
        {"mode": "E", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "E", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
    ]
    for name in ("camera_disconnect", "model_error", "queue_overflow"):
        events.append({"mode": "E", "type": "fault", "fault_kind": name, "reaction_ms": 250, "safe_state": "stopped"})
    report = summarize_mode(events, "E", GATES)
    assert report["passed"]
    assert all(row["passed"] for row in report["faults"])


def test_acceptance_requires_complete_matrix() -> None:
    report = build_report([], ["C"], GATES, "acceptance")
    assert not report["matrix_complete"]
    assert not report["passed"]


def test_empty_smoke_report_does_not_pass_vacuously() -> None:
    assert not build_report([], [], GATES, "smoke")["passed"]


def test_acceptance_rejects_unbounded_queue_and_stale_motion() -> None:
    events = [vision_event("C", index / 20) for index in range(31)]
    events[10].update({
        "frame_age_ms": 400,
        "obstacle_age_ms": 500,
        "queue_depth": 3,
        "motion_authorized": True,
        "published": True,
    })
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", GATES)
    assert not report["passed"]
    assert not report["checks"]["bounded_latest_frame_queue"]
    assert not report["checks"]["no_stale_frame_published"]
    assert not report["checks"]["stale_evidence_blocks_motion"]


def test_stale_unpublished_frame_with_motion_blocked_is_safe() -> None:
    events = [vision_event("E", index / 20) for index in range(31)]
    events[10].update({
        "frame_age_ms": 400,
        "obstacle_age_ms": 500,
        "motion_authorized": False,
        "published": False,
    })
    events += [
        {"mode": "E", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "E", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
    ]
    for name in ("camera_disconnect", "model_error", "queue_overflow"):
        events.append({"mode": "E", "type": "fault", "fault_kind": name, "reaction_ms": 250, "safe_state": "stopped"})
    report = summarize_mode(events, "E", GATES)
    assert report["passed"]
    assert report["checks"]["no_stale_frame_published"]
    assert report["checks"]["stale_evidence_blocks_motion"]


def test_stale_pose_alignment_alone_blocks_acceptance_and_motion() -> None:
    events = [vision_event("C", index / 20) for index in range(31)]
    events[10].update({"pose_age_ms": 300, "motion_authorized": True})
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", GATES)
    assert not report["checks"]["authorized_pose_age_p99"]
    assert not report["checks"]["stale_evidence_blocks_motion"]


def test_optional_ground_plane_evidence_is_strict_when_enabled() -> None:
    gates = GATES | {
        "require_ground_plane_evidence": True,
        "max_ground_plane_age_ms": 150.0,
    }
    events = [vision_event("C", index / 20, ground_plane_age_ms=50) for index in range(31)]
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", gates)
    assert report["passed"]
    assert report["checks"]["authorized_ground_plane_age_p99"]
    events[10].update({"ground_plane_age_ms": 300, "motion_authorized": True})
    failed = summarize_mode(events, "C", gates)
    assert not failed["checks"]["authorized_ground_plane_age_p99"]
    assert not failed["checks"]["stale_evidence_blocks_motion"]


def test_required_ground_plane_field_cannot_be_omitted() -> None:
    gates = GATES | {
        "require_ground_plane_evidence": True,
        "max_ground_plane_age_ms": 150.0,
    }
    events = [vision_event("C", index / 20) for index in range(31)]
    report = summarize_mode(events, "C", gates)
    assert not report["checks"]["freshness_telemetry"]
    assert not report["checks"]["authorized_ground_plane_age_p99"]


def test_ground_plane_gate_upgrades_acceptance_report_schema() -> None:
    gates = GATES | {
        "require_ground_plane_evidence": True,
        "max_ground_plane_age_ms": 150.0,
    }
    report = build_report([], ["C"], gates, "smoke")
    assert report["schema"] == "sanitation-s100p-acceptance/5"
    assert build_report([], ["C"], GATES, "smoke")["schema"] == "sanitation-s100p-acceptance/4"


def test_negative_ground_plane_age_is_invalid_evidence() -> None:
    gates = GATES | {
        "require_ground_plane_evidence": True,
        "max_ground_plane_age_ms": 150.0,
    }
    events = [vision_event("C", index / 20, ground_plane_age_ms=50) for index in range(31)]
    events[0]["ground_plane_age_ms"] = -1
    report = summarize_mode(events, "C", gates)
    assert not report["checks"]["ground_plane_age_values_valid"]
    assert not report["passed"]


def test_dynamic_prediction_telemetry_is_required_and_budgeted_when_enabled() -> None:
    gates = GATES | {
        "require_dynamic_prediction_evidence": True,
        "max_dynamic_tracking_p99_ms": 10.0,
    }
    events = [vision_event(
        "C", index / 20,
        dynamic_tracking_ms=2.5,
        dynamic_track_count=1,
        dynamic_prediction_cells=120,
    ) for index in range(31)]
    events += [
        {"mode": "C", "type": "system", "timestamp_s": 0, "temperature_c": 60, "vision_memory_mb": 300},
        {"mode": "C", "type": "system", "timestamp_s": 1.5, "temperature_c": 61, "vision_memory_mb": 301},
        {"mode": "C", "type": "llm", "tps": 24, "ttft_ms": 130},
    ]
    report = summarize_mode(events, "C", gates)
    assert report["passed"]
    assert report["checks"]["dynamic_tracking_p99_ms"]
    assert report["vision"]["freshness"]["dynamic_track_count_max"] == 1
    events[10]["dynamic_tracking_ms"] = 20.0
    failed = summarize_mode(events, "C", gates)
    assert not failed["checks"]["dynamic_tracking_p99_ms"]


def test_dynamic_prediction_gate_upgrades_schema_and_rejects_missing_fields() -> None:
    gates = GATES | {
        "require_dynamic_prediction_evidence": True,
        "max_dynamic_tracking_p99_ms": 10.0,
    }
    report = build_report([], ["C"], gates, "smoke")
    assert report["schema"] == "sanitation-s100p-acceptance/6"
    events = [vision_event("C", index / 20) for index in range(31)]
    failed = summarize_mode(events, "C", gates)
    assert not failed["checks"]["freshness_telemetry"]
    assert not failed["checks"]["dynamic_prediction_telemetry_valid"]
