from __future__ import annotations

import json
from pathlib import Path

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import decode_frame
from sanitation_vision.plan_monitor import RollingPlanSupervisor
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from sanitation_vision.runtime_scheduler import CapturedFrame, LatestFrameScheduler


def main() -> None:
    output = Path("output/runtime_overload_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = LatestFrameScheduler()
    timeline: list[dict] = []

    runtime.submit(CapturedFrame(1, 0.00, "frame-1"))
    runtime.submit(CapturedFrame(2, 0.05, "frame-2"))
    initial = runtime.schedule_latest(0.06, near_candidate=True)
    timeline.append({"event": "latest_frame_dispatch", **initial.as_dict()})
    runtime.record_result("obstacle", capture_timestamp_s=0.05, completion_timestamp_s=0.09)
    runtime.record_pose_alignment(0.05)
    timeline.append({"event": "fresh_obstacle", **runtime.report(0.09)})

    for index in range(6):
        mode = runtime.observe_cycle(0.14)
        timeline.append({"event": "deadline_miss", "index": index + 1, "mode": mode})
    # Wait until both the unchanged obstacle cadence and the critical SEARCH
    # cadence are due; near refinement must nevertheless remain disabled.
    runtime.submit(CapturedFrame(3, 0.26, "frame-3"))
    runtime.record_pose_alignment(0.26)
    overloaded = runtime.schedule_latest(0.27, near_candidate=True)
    timeline.append({"event": "critical_dispatch", **overloaded.as_dict()})
    runtime.record_result("obstacle", capture_timestamp_s=0.26, completion_timestamp_s=0.30)

    for index in range(20):
        runtime.observe_cycle(0.05)
    timeline.append({"event": "hysteretic_recovery", **runtime.report(0.30)})
    timeout = runtime.report(0.56)
    timeline.append({"event": "camera_timeout", **timeout})

    grid = SemanticOccupancyGrid(GridConfig(
        width_m=6.0, height_m=4.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-2.0,
    ))
    grid.update_litter([(5.0, 0.0)], label="litter", score=1.0)
    pose = Pose2D(1.0, 0.0, 0.0)
    planner_config = PlannerConfig(
        vehicle_radius_m=0.2, safety_margin_m=0.2,
        cleaning_radius_m=0.25,
    )
    plan = EnergyAwarePlanner(grid, planner_config).plan(pose)
    supervisor = RollingPlanSupervisor()
    supervisor.arm(plan, now_s=0.0)
    stop_event = supervisor.observe_runtime_safety(
        motion_authorized=bool(timeout["motion_authorized"]),
        reasons=timeout["safety_reasons"],
    )
    preempt = bytes.fromhex(stop_event["preempt_stop_hex"])
    (output / "preempt_stop.bin").write_bytes(preempt)
    decoded = decode_frame(preempt)

    payload = {
        "schema": "sanitation-runtime-overload-demo/1",
        "provenance": "deterministic synthetic scheduler regression; not S100P timing evidence",
        "checks": {
            "old_frame_replaced": timeline[0]["frame_id"] == 2,
            "obstacle_first": timeline[0]["models"][0] == "obstacle",
            "critical_disables_near": timeline[8]["models"] == ["obstacle", "search"],
            "recovered_to_nominal": timeline[-2]["mode"] == "nominal",
            "timeout_blocks_motion": not timeline[-1]["motion_authorized"],
            "timeout_emits_preempt_stop": (
                len(preempt) == 40 and decoded.action == "stop" and decoded.preempt
            ),
            "stop_ack_gate_armed": supervisor.state == "STOP_PENDING",
        },
        "timeline": timeline,
        "runtime_stop_event": stop_event,
    }
    payload["passed"] = all(payload["checks"].values())
    report = output / "report.json"
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 2)


if __name__ == "__main__":
    main()
