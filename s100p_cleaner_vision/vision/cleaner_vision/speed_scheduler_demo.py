from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from .compute_scheduler import AdaptiveComputeScheduler, ScheduledFrame


def _decision_payload(decision: Any) -> dict[str, Any]:
    payload = asdict(decision)
    frame = payload.get("frame")
    if frame is not None:
        frame["payload"] = None
    payload["roles"] = list(decision.roles)
    return payload


def _run_pair(
    *,
    speed_mps: float,
    interval_ms: float,
    candidate_present: bool,
) -> dict[str, Any]:
    scheduler = AdaptiveComputeScheduler()
    decisions = []
    first_capture = 1_000_000_000
    for index, capture_ns in enumerate(
        (first_capture, first_capture + int(round(interval_ms * 1_000_000.0))), 1
    ):
        scheduler.submit(ScheduledFrame(
            index,
            capture_ns,
            None,
            vehicle_speed_mps=speed_mps,
            speed_sample_monotonic_ns=capture_ns,
        ))
        decisions.append(_decision_payload(scheduler.schedule(
            capture_ns + 1_000_000,
            candidate_present=candidate_present,
        )))
    return {
        "speed_mps": speed_mps,
        "frame_interval_ms": interval_ms,
        "decisions": decisions,
        "final_scheduler": scheduler.report(),
    }


def build_report() -> dict[str, Any]:
    low = _run_pair(speed_mps=0.2, interval_ms=67.0, candidate_present=True)
    cruise = _run_pair(speed_mps=1.2, interval_ms=67.0, candidate_present=True)
    excessive_for_cadence = _run_pair(
        speed_mps=2.0,
        interval_ms=60.0,
        candidate_present=True,
    )
    stale = AdaptiveComputeScheduler()
    stale.submit(ScheduledFrame(
        1,
        1_000_000_000,
        None,
        vehicle_speed_mps=0.1,
        speed_sample_monotonic_ns=800_000_000,
    ))
    stale_decision = stale.schedule(1_001_000_000, candidate_present=True)
    return {
        "schema": "cleaner.vision-speed-aware-scheduler-smoke/1.0",
        "scope": (
            "Deterministic host scheduler smoke with synthetic clocks and speeds; "
            "not S100P latency, vehicle speed qualification, energy measurement, "
            "obstacle accuracy, or motion authorization."
        ),
        "policy_interpretation": {
            "safety_role_never_reduced": "obstacle",
            "continuous_candidate_role": "search",
            "speed_suppressed_roles": ["refine", "leaf", "surface"],
            "maximum_auxiliary_speed_mps": 0.6,
            "maximum_obstacle_travel_per_sample_m": 0.1,
            "stale_speed_rate_assumption": "maximum_supported_speed_mps",
            "spatial_sampling_metric_scope": "scheduled capture frames, not successful inference results",
            "limits_are_target_vehicle_qualified": False,
        },
        "scenarios": {
            "low_speed_candidate_refinement": low,
            "cruise_safety_first": cruise,
            "camera_cadence_too_low_for_speed": excessive_for_cadence,
            "stale_speed_sample": {
                "decision": _decision_payload(stale_decision),
                "final_scheduler": stale.report(),
            },
        },
        "expected_invariants": {
            "low_speed_first_roles": ["obstacle", "search", "refine"],
            "cruise_first_roles": ["obstacle", "search"],
            "cruise_optional_models_suppressed": True,
            "cruise_second_obstacle_spatial_sampling_met": True,
            "two_mps_required_obstacle_fps": 20.0,
            "two_mps_second_obstacle_spatial_sampling_met": False,
            "stale_speed_optional_models_suppressed": True,
            "stale_speed_required_obstacle_fps": 50.0,
            "stale_speed_spatial_sampling_met": False,
        },
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic speed-aware scheduler evidence")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite scheduler smoke report: {output}")
    report = build_report()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
