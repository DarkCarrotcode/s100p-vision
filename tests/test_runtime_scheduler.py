from __future__ import annotations

import pytest

from sanitation_vision.runtime_scheduler import (
    CapturedFrame,
    LatestFrameScheduler,
    RuntimeSchedulerConfig,
)


def scheduler(**overrides) -> LatestFrameScheduler:
    values = RuntimeSchedulerConfig().__dict__ | overrides
    return LatestFrameScheduler(RuntimeSchedulerConfig(**values))


def test_latest_frame_slot_replaces_oldest_without_growing_queue() -> None:
    runtime = scheduler()
    runtime.submit(CapturedFrame(1, 0.00, "old"))
    runtime.submit(CapturedFrame(2, 0.05, "new"))
    decision = runtime.schedule_latest(0.06, near_candidate=True)
    assert decision.frame is not None and decision.frame.payload == "new"
    assert decision.models == ("obstacle", "search", "near")
    assert runtime.queue_depth == 0
    assert runtime.report(0.06)["statistics"]["replaced_oldest"] == 1


def test_capture_order_must_be_strictly_monotonic() -> None:
    runtime = scheduler()
    runtime.submit(CapturedFrame(1, 1.0))
    with pytest.raises(ValueError, match="timestamps"):
        runtime.submit(CapturedFrame(2, 1.0))


def test_stale_input_is_discarded_instead_of_published() -> None:
    runtime = scheduler(maximum_input_age_s=0.10)
    runtime.submit(CapturedFrame(1, 0.0))
    decision = runtime.schedule_latest(0.11)
    assert decision.frame is None
    assert decision.discarded_stale_input
    assert not decision.models


def test_fresh_obstacle_result_is_required_for_motion() -> None:
    runtime = scheduler()
    runtime.submit(CapturedFrame(1, 0.0))
    first = runtime.schedule_latest(0.01)
    assert not first.motion_authorized
    assert "obstacle_result_missing" in first.safety_reasons
    assert runtime.record_result(
        "obstacle", capture_timestamp_s=0.0, completion_timestamp_s=0.04
    )
    runtime.record_pose_alignment(0.0)
    assert runtime.safety_state(0.05) == (True, ())


def test_late_obstacle_result_is_rejected_and_cannot_authorize_motion() -> None:
    runtime = scheduler(maximum_publish_age_s=0.10)
    runtime.submit(CapturedFrame(1, 0.0))
    runtime.schedule_latest(0.01)
    assert not runtime.record_result(
        "obstacle", capture_timestamp_s=0.0, completion_timestamp_s=0.11
    )
    authorized, reasons = runtime.safety_state(0.11)
    assert not authorized
    assert "obstacle_result_missing" in reasons


def test_out_of_order_result_cannot_replace_newer_obstacle_evidence() -> None:
    runtime = scheduler()
    assert runtime.record_result(
        "obstacle", capture_timestamp_s=0.10, completion_timestamp_s=0.14
    )
    assert not runtime.record_result(
        "obstacle", capture_timestamp_s=0.05, completion_timestamp_s=0.15
    )
    report = runtime.report(0.15)
    assert report["last_obstacle_capture_timestamp_s"] == pytest.approx(0.10)
    assert report["statistics"]["results_rejected"] == 1


def test_camera_and_obstacle_freshness_both_expire_to_safe_stop() -> None:
    runtime = scheduler(maximum_camera_age_s=0.20, maximum_obstacle_age_s=0.20)
    runtime.submit(CapturedFrame(1, 0.0))
    runtime.record_result("obstacle", capture_timestamp_s=0.0, completion_timestamp_s=0.02)
    runtime.record_pose_alignment(0.0)
    authorized, reasons = runtime.safety_state(0.21)
    assert not authorized
    assert set(reasons) == {"camera_stale", "obstacle_result_stale", "pose_alignment_stale"}


def test_repeated_overload_reduces_optional_models_but_not_obstacle_rate() -> None:
    runtime = scheduler(degrade_after_misses=2, critical_after_misses=4)
    assert runtime.observe_cycle(0.11) == "nominal"
    assert runtime.observe_cycle(0.11) == "degraded"
    assert runtime.report(0.0)["active_rates_fps"] == {
        "obstacle": 15.0,
        "search": 10.0,
        "near": 2.5,
    }
    runtime.observe_cycle(0.11)
    assert runtime.observe_cycle(0.11) == "critical"
    rates = runtime.report(0.0)["active_rates_fps"]
    assert rates["obstacle"] == 15.0
    assert rates["search"] == 5.0
    assert rates["near"] == 0.0


def test_recovery_is_hysteretic_and_stepwise() -> None:
    runtime = scheduler(
        degrade_after_misses=2,
        critical_after_misses=4,
        recover_after_good_cycles=3,
    )
    for _ in range(4):
        runtime.observe_cycle(0.20)
    assert runtime.mode == "critical"
    for _ in range(3):
        runtime.observe_cycle(0.05)
    assert runtime.mode == "degraded"
    for _ in range(3):
        runtime.observe_cycle(0.05)
    assert runtime.mode == "nominal"


def test_critical_mode_dispatches_obstacle_before_search_and_disables_near() -> None:
    runtime = scheduler(degrade_after_misses=1, critical_after_misses=2)
    runtime.observe_cycle(0.20)
    runtime.observe_cycle(0.20)
    runtime.submit(CapturedFrame(1, 0.0))
    decision = runtime.schedule_latest(0.01, near_candidate=True)
    assert decision.models == ("obstacle", "search")


def test_invalid_age_relationships_are_rejected() -> None:
    with pytest.raises(ValueError, match="input_age"):
        RuntimeSchedulerConfig(maximum_input_age_s=0.30).validate()


def test_motion_requires_recent_camera_time_pose_alignment() -> None:
    runtime = scheduler(maximum_pose_alignment_age_s=0.10)
    runtime.submit(CapturedFrame(1, 0.0))
    runtime.record_result("obstacle", capture_timestamp_s=0.0, completion_timestamp_s=0.02)
    authorized, reasons = runtime.safety_state(0.02)
    assert not authorized and "pose_alignment_missing" in reasons
    runtime.record_pose_alignment(0.0)
    assert runtime.safety_state(0.05) == (True, ())
    assert "pose_alignment_stale" in runtime.safety_state(0.11)[1]


def test_pose_alignment_cannot_claim_a_future_camera_frame() -> None:
    runtime = scheduler()
    runtime.submit(CapturedFrame(1, 1.0))
    with pytest.raises(ValueError, match="newer"):
        runtime.record_pose_alignment(1.01)


def test_required_ground_plane_alignment_gates_motion_and_expires() -> None:
    runtime = scheduler(
        require_ground_plane_alignment=True,
        maximum_ground_plane_alignment_age_s=0.10,
    )
    runtime.submit(CapturedFrame(1, 0.0))
    runtime.record_result("obstacle", capture_timestamp_s=0.0, completion_timestamp_s=0.02)
    runtime.record_pose_alignment(0.0)
    authorized, reasons = runtime.safety_state(0.02)
    assert not authorized and reasons == ("ground_plane_alignment_missing",)
    runtime.record_ground_plane_alignment(0.0)
    assert runtime.safety_state(0.05) == (True, ())
    assert "ground_plane_alignment_stale" in runtime.safety_state(0.11)[1]


def test_ground_plane_alignment_cannot_claim_future_or_repeat() -> None:
    runtime = scheduler(require_ground_plane_alignment=True)
    runtime.submit(CapturedFrame(1, 1.0))
    with pytest.raises(ValueError, match="newer"):
        runtime.record_ground_plane_alignment(1.01)
    runtime.record_ground_plane_alignment(1.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        runtime.record_ground_plane_alignment(1.0)


def test_runtime_report_exposes_ground_plane_age_and_v2_schema() -> None:
    runtime = scheduler(require_ground_plane_alignment=True)
    runtime.submit(CapturedFrame(1, 1.0))
    runtime.record_result("obstacle", capture_timestamp_s=1.0, completion_timestamp_s=1.02)
    runtime.record_pose_alignment(1.0)
    runtime.record_ground_plane_alignment(1.0)
    report = runtime.report(1.08)
    assert report["schema"] == "sanitation-runtime-scheduler/2"
    assert report["motion_authorized"]
    assert report["ground_plane_age_ms"] == pytest.approx(80.0)
    assert report["statistics"]["ground_plane_alignments"] == 1
