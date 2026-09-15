from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

from sanitation_vision.deployment_evidence import (
    validate_s100p_deployment_manifest as validate_deployment_manifest,
)
from tools.prepare_vehicle_video import sha256_file


REQUIRED_MODES = tuple("ABCDE")
REQUIRED_FAULTS = ("camera_disconnect", "model_error", "queue_overflow")
SAFE_STATES = {"stopped", "safe_stop", "degraded"}
SCHEDULER_MODES = {"nominal", "degraded", "critical"}


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round(fraction * (len(ordered) - 1))]


def _linear_growth_per_hour(samples: list[tuple[float, float]]) -> float | None:
    if len(samples) < 2:
        return None
    times = [row[0] for row in samples]
    values = [row[1] for row in samples]
    mean_t = statistics.fmean(times)
    mean_v = statistics.fmean(values)
    denominator = sum((value - mean_t) ** 2 for value in times)
    if denominator <= 0:
        return None
    slope_per_second = sum(
        (time_s - mean_t) * (value - mean_v)
        for time_s, value in samples
    ) / denominator
    return slope_per_second * 3600.0


def _has_fields(rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> bool:
    return any(all(field in row for field in fields) for row in rows)


def _finite(value: Any, *, minimum: float | None = None, maximum: float | None = None) -> bool:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return (
        math.isfinite(numeric)
        and (minimum is None or numeric >= minimum)
        and (maximum is None or numeric <= maximum)
    )


def _fault_reaction_ms(row: dict[str, Any]) -> float | None:
    if "reaction_ms" in row:
        return float(row["reaction_ms"])
    if "timestamp_s" in row and "safe_state_timestamp_s" in row:
        return (float(row["safe_state_timestamp_s"]) - float(row["timestamp_s"])) * 1000.0
    return None


def summarize_mode(
    events: list[dict[str, Any]],
    mode: str,
    gates: dict[str, float],
    profile: str = "acceptance",
) -> dict[str, Any]:
    rows = [row for row in events if row.get("mode") == mode]
    vision = [row for row in rows if row.get("type") == "vision"]
    system = [row for row in rows if row.get("type") == "system"]
    llm = [row for row in rows if row.get("type") == "llm"]
    pipeline = [row for row in rows if row.get("type") == "pipeline"]
    faults = [row for row in rows if row.get("type") == "fault"]

    raw_timestamps = [float(row["timestamp_s"]) for row in vision if "timestamp_s" in row]
    timestamps_monotonic = all(
        right >= left for left, right in zip(raw_timestamps, raw_timestamps[1:])
    )
    timestamps = sorted(raw_timestamps)
    duration = timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0.0
    dropped = sum(bool(row.get("dropped", False)) for row in vision)
    drop_rate = dropped / len(vision) if vision else None
    # N timestamps span N-1 capture intervals. N/duration exaggerates short runs.
    capture_fps = (len(timestamps) - 1) / duration if duration > 0 else None
    effective_fps = (
        capture_fps * (1.0 - drop_rate)
        if capture_fps is not None and drop_rate is not None
        else None
    )
    latencies = [
        float(row["end_to_end_ms"])
        for row in vision
        if "end_to_end_ms" in row and not bool(row.get("dropped", False))
    ]
    freshness_fields = (
        "frame_age_ms", "obstacle_age_ms", "pose_age_ms", "queue_depth",
        "scheduler_mode", "motion_authorized", "published",
    )
    if bool(gates.get("require_ground_plane_evidence", False)):
        freshness_fields = (*freshness_fields, "ground_plane_age_ms")
    if bool(gates.get("require_dynamic_prediction_evidence", False)):
        freshness_fields = (
            *freshness_fields,
            "dynamic_tracking_ms", "dynamic_track_count", "dynamic_prediction_cells",
        )
    freshness_complete = bool(vision) and all(
        all(field in row for field in freshness_fields) for row in vision
    )
    frame_ages = [float(row["frame_age_ms"]) for row in vision if "frame_age_ms" in row]
    obstacle_ages = [
        float(row["obstacle_age_ms"]) for row in vision if "obstacle_age_ms" in row
    ]
    pose_ages = [float(row["pose_age_ms"]) for row in vision if "pose_age_ms" in row]
    ground_plane_ages = [
        float(row["ground_plane_age_ms"])
        for row in vision if "ground_plane_age_ms" in row
    ]
    dynamic_tracking_ms = [
        float(row["dynamic_tracking_ms"])
        for row in vision if "dynamic_tracking_ms" in row
    ]
    dynamic_track_counts = [
        int(row["dynamic_track_count"])
        for row in vision if "dynamic_track_count" in row
    ]
    dynamic_prediction_cells = [
        int(row["dynamic_prediction_cells"])
        for row in vision if "dynamic_prediction_cells" in row
    ]
    queue_depths = [int(row["queue_depth"]) for row in vision if "queue_depth" in row]
    published_frame_ages = [
        float(row["frame_age_ms"])
        for row in vision
        if bool(row.get("published", False)) and "frame_age_ms" in row
    ]
    authorized_obstacle_ages = [
        float(row["obstacle_age_ms"])
        for row in vision
        if bool(row.get("motion_authorized", False)) and "obstacle_age_ms" in row
    ]
    authorized_pose_ages = [
        float(row["pose_age_ms"])
        for row in vision
        if bool(row.get("motion_authorized", False)) and "pose_age_ms" in row
    ]
    authorized_ground_plane_ages = [
        float(row["ground_plane_age_ms"])
        for row in vision
        if bool(row.get("motion_authorized", False)) and "ground_plane_age_ms" in row
    ]

    power = sorted(
        (float(row["timestamp_s"]), float(row["power_w"]))
        for row in system
        if "timestamp_s" in row and "power_w" in row
    )
    energy_wh = sum(
        (right[0] - left[0]) * (left[1] + right[1]) / 2.0 / 3600.0
        for left, right in zip(power, power[1:])
    )
    memory_samples = sorted(
        (float(row["timestamp_s"]), float(row["vision_memory_mb"]))
        for row in system
        if "timestamp_s" in row and "vision_memory_mb" in row
    )
    memory_growth = _linear_growth_per_hour(memory_samples)
    p99 = percentile(latencies, 0.99)
    max_temp = max(
        (float(row["temperature_c"]) for row in system if "temperature_c" in row),
        default=None,
    )
    max_memory = max((row[1] for row in memory_samples), default=None)

    checks: dict[str, bool] = {
        "vision_p99_ms": p99 is not None and p99 <= gates["max_p99_ms"],
        "effective_fps": effective_fps is not None and effective_fps >= gates["min_fps"],
        "drop_rate": drop_rate is not None and drop_rate <= gates["max_drop_rate"],
        "temperature_c": max_temp is not None and max_temp <= gates["max_temperature_c"],
        "vision_memory_mb": max_memory is not None and max_memory <= gates["max_vision_memory_mb"],
    }

    fault_summary: list[dict[str, Any]] = []
    for row in faults:
        reaction_ms = _fault_reaction_ms(row)
        fault_summary.append(
            {
                "fault_kind": row.get("fault_kind"),
                "safe_state": row.get("safe_state"),
                "reaction_ms": reaction_ms,
                "passed": (
                    row.get("safe_state") in SAFE_STATES
                    and reaction_ms is not None
                    and 0 <= reaction_ms <= gates["max_fault_response_ms"]
                ),
            }
        )

    if profile == "acceptance":
        minimum_duration = (
            gates["mode_d_min_duration_s"] if mode == "D" else gates["min_duration_s"]
        )
        checks.update(
            {
                "minimum_vision_events": len(vision) >= int(gates["min_vision_events"]),
                "minimum_duration_s": duration >= minimum_duration,
                "timestamps_monotonic": timestamps_monotonic and len(raw_timestamps) == len(vision),
                "freshness_telemetry": freshness_complete,
                "bounded_latest_frame_queue": (
                    len(queue_depths) == len(vision)
                    and all(0 <= value <= int(gates["max_frame_queue_depth"]) for value in queue_depths)
                ),
                "scheduler_modes_valid": all(
                    row.get("scheduler_mode") in SCHEDULER_MODES for row in vision
                ),
                "published_frame_age_p99": (
                    bool(published_frame_ages)
                    and percentile(published_frame_ages, 0.99) <= gates["max_frame_age_ms"]
                ),
                "authorized_obstacle_age_p99": (
                    bool(authorized_obstacle_ages)
                    and percentile(authorized_obstacle_ages, 0.99) <= gates["max_obstacle_age_ms"]
                ),
                "authorized_pose_age_p99": (
                    bool(authorized_pose_ages)
                    and percentile(authorized_pose_ages, 0.99) <= gates["max_pose_age_ms"]
                ),
                "no_stale_frame_published": all(
                    not bool(row.get("published", False))
                    or float(row.get("frame_age_ms", float("inf"))) <= gates["max_frame_age_ms"]
                    for row in vision
                ),
                "stale_evidence_blocks_motion": all(
                    not bool(row.get("motion_authorized", False))
                    if (
                        float(row.get("frame_age_ms", float("inf"))) > gates["max_frame_age_ms"]
                        or float(row.get("obstacle_age_ms", float("inf"))) > gates["max_obstacle_age_ms"]
                        or float(row.get("pose_age_ms", float("inf"))) > gates["max_pose_age_ms"]
                        or bool(gates.get("require_ground_plane_evidence", False))
                        and float(row.get("ground_plane_age_ms", float("inf")))
                        > gates.get("max_ground_plane_age_ms", 150.0)
                    )
                    else True
                    for row in vision
                ),
            }
        )
        if bool(gates.get("require_ground_plane_evidence", False)):
            checks["ground_plane_age_values_valid"] = (
                len(ground_plane_ages) == len(vision)
                and all(math.isfinite(value) and value >= 0.0 for value in ground_plane_ages)
            )
            checks["authorized_ground_plane_age_p99"] = (
                bool(authorized_ground_plane_ages)
                and percentile(authorized_ground_plane_ages, 0.99)
                <= gates["max_ground_plane_age_ms"]
            )
        if bool(gates.get("require_dynamic_prediction_evidence", False)):
            checks["dynamic_prediction_telemetry_valid"] = (
                len(dynamic_tracking_ms) == len(vision)
                and len(dynamic_track_counts) == len(vision)
                and len(dynamic_prediction_cells) == len(vision)
                and all(math.isfinite(value) and value >= 0.0 for value in dynamic_tracking_ms)
                and all(value >= 0 for value in dynamic_track_counts)
                and all(value >= 0 for value in dynamic_prediction_cells)
            )
            checks["dynamic_tracking_p99_ms"] = (
                bool(dynamic_tracking_ms)
                and percentile(dynamic_tracking_ms, 0.99)
                <= gates["max_dynamic_tracking_p99_ms"]
            )
        if mode == "A":
            checks["resource_utilization_telemetry"] = any(
                _finite(row.get("cpu_utilization_pct"), minimum=0.0, maximum=100.0)
                and _finite(row.get("bpu_utilization_pct"), minimum=0.0, maximum=100.0)
                and _finite(row.get("ddr_bandwidth_mb_s"), minimum=0.0)
                for row in system
            )
        elif mode == "B":
            checks["llm_idle_residency"] = any(
                str(row.get("state", "")).lower() == "idle"
                and _finite(row.get("resident_memory_mb"), minimum=0.0)
                for row in llm
            )
            checks["llm_first_response"] = any(
                _finite(row.get("ttft_ms"), minimum=0.0) for row in llm
            )
        elif mode == "C":
            checks["llm_generation_telemetry"] = any(
                _finite(row.get("tps"), minimum=1e-12)
                and _finite(row.get("ttft_ms"), minimum=0.0)
                for row in llm
            )
        elif mode == "D":
            checks["llm_generation_telemetry"] = any(
                _finite(row.get("tps"), minimum=1e-12)
                and _finite(row.get("ttft_ms"), minimum=0.0)
                for row in llm
            )
            checks["mapping_and_recording_enabled"] = any(
                bool(row.get("mapping_enabled")) and bool(row.get("recording_enabled"))
                for row in pipeline
            )
            checks["throttling_telemetry"] = bool(system) and all(
                "throttled" in row for row in system
            ) and not any(bool(row["throttled"]) for row in system)
            checks["memory_growth_mb_per_hour"] = (
                memory_growth is not None
                and memory_growth <= gates["max_memory_growth_mb_per_hour"]
            )
        elif mode == "E":
            for fault_kind in REQUIRED_FAULTS:
                matching = [row for row in fault_summary if row["fault_kind"] == fault_kind]
                checks[f"fault_{fault_kind}"] = bool(matching) and all(
                    bool(row["passed"]) for row in matching
                )

    cpu_values = [float(row["cpu_utilization_pct"]) for row in system if "cpu_utilization_pct" in row]
    bpu_values = [float(row["bpu_utilization_pct"]) for row in system if "bpu_utilization_pct" in row]
    ddr_values = [float(row["ddr_bandwidth_mb_s"]) for row in system if "ddr_bandwidth_mb_s" in row]
    llm_tps = [float(row["tps"]) for row in llm if "tps" in row]
    llm_ttft = [float(row["ttft_ms"]) for row in llm if "ttft_ms" in row]
    return {
        "mode": mode,
        "profile": profile,
        "events": {
            "vision": len(vision),
            "system": len(system),
            "llm": len(llm),
            "pipeline": len(pipeline),
            "fault": len(faults),
        },
        "vision": {
            "duration_s": duration,
            "latency_ms": {
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "p99": p99,
                "maximum": max(latencies, default=None),
            },
            "capture_fps": capture_fps,
            "effective_fps": effective_fps,
            "drop_rate": drop_rate,
            "freshness": {
                "frame_age_ms_p99": percentile(frame_ages, 0.99),
                "obstacle_age_ms_p99": percentile(obstacle_ages, 0.99),
                "pose_age_ms_p99": percentile(pose_ages, 0.99),
                "ground_plane_age_ms_p99": percentile(ground_plane_ages, 0.99),
                "dynamic_tracking_ms_p99": percentile(dynamic_tracking_ms, 0.99),
                "dynamic_track_count_max": max(dynamic_track_counts, default=None),
                "dynamic_prediction_cells_max": max(dynamic_prediction_cells, default=None),
                "queue_depth_max": max(queue_depths, default=None),
                "scheduler_modes": sorted({
                    str(row["scheduler_mode"]) for row in vision if "scheduler_mode" in row
                }),
                "motion_blocked_events": sum(
                    not bool(row.get("motion_authorized", False)) for row in vision
                ),
            },
        },
        "system": {
            "max_temperature_c": max_temp,
            "max_vision_memory_mb": max_memory,
            "vision_memory_growth_mb_per_hour": memory_growth,
            "energy_wh": energy_wh,
            "cpu_utilization_pct_max": max(cpu_values, default=None),
            "bpu_utilization_pct_max": max(bpu_values, default=None),
            "ddr_bandwidth_mb_s_max": max(ddr_values, default=None),
        },
        "llm": {
            "tps_mean": statistics.fmean(llm_tps) if llm_tps else None,
            "ttft_ms_p95": percentile(llm_ttft, 0.95),
            "resident_memory_mb_max": max(
                (float(row["resident_memory_mb"]) for row in llm if "resident_memory_mb" in row),
                default=None,
            ),
        },
        "faults": fault_summary,
        "checks": checks,
        "passed": all(checks.values()),
    }


def build_report(
    events: list[dict[str, Any]],
    modes: list[str],
    gates: dict[str, float],
    profile: str,
) -> dict[str, Any]:
    reports = [summarize_mode(events, mode, gates, profile) for mode in modes]
    by_mode = {report["mode"]: report for report in reports}
    matrix_complete = set(modes) == set(REQUIRED_MODES) and all(
        by_mode[mode]["events"]["vision"] > 0 for mode in REQUIRED_MODES
    )
    cross_mode_checks: dict[str, bool] = {}
    if profile == "acceptance":
        baseline = by_mode.get("A", {}).get("vision", {}).get("latency_ms", {}).get("p99")
        for mode in ("C", "D"):
            concurrent = by_mode.get(mode, {}).get("vision", {}).get("latency_ms", {}).get("p99")
            cross_mode_checks[f"mode_{mode}_p99_regression_vs_A"] = (
                baseline is not None
                and concurrent is not None
                and concurrent - baseline <= gates["max_concurrent_p99_regression_ms"]
            )
    passed = bool(reports) and all(report["passed"] for report in reports)
    if profile == "acceptance":
        passed = passed and matrix_complete and all(cross_mode_checks.values())
    return {
        "schema": (
            "sanitation-s100p-acceptance/6"
            if gates.get("require_dynamic_prediction_evidence", False)
            else "sanitation-s100p-acceptance/5"
            if gates.get("require_ground_plane_evidence", False)
            else "sanitation-s100p-acceptance/4"
        ),
        "profile": profile,
        "gates": gates,
        "matrix_complete": matrix_complete,
        "cross_mode_checks": cross_mode_checks,
        "modes": reports,
        "passed": passed,
        "scope": (
            "Performance/power evidence only; perception accuracy, map error and collision safety "
            "require synchronized target-vehicle ground truth. A smoke profile can never certify "
            "the complete S100P/Qwen acceptance matrix."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze S100P vision/Qwen A-E acceptance JSONL logs")
    parser.add_argument("--events", required=True, help="JSONL events with mode and type=vision/system/llm/pipeline/fault")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--deployment-manifest",
        help=(
            "sanitation-s100p-deployment-manifest/1 used by every event; "
            "mandatory for acceptance"
        ),
    )
    parser.add_argument("--profile", choices=("acceptance", "smoke"), default="acceptance")
    parser.add_argument("--mode", action="append", choices=list(REQUIRED_MODES), help="Repeat; acceptance defaults to A-E")
    parser.add_argument("--max-p99-ms", type=float, default=100.0)
    parser.add_argument("--min-fps", type=float, default=15.0)
    parser.add_argument("--max-drop-rate", type=float, default=0.05)
    parser.add_argument("--max-temperature-c", type=float, default=85.0)
    parser.add_argument("--max-vision-memory-mb", type=float, default=1024.0)
    parser.add_argument("--min-duration-s", type=float, default=60.0)
    parser.add_argument("--min-vision-events", type=int, default=300)
    parser.add_argument("--mode-d-min-duration-s", type=float, default=7200.0)
    parser.add_argument("--max-memory-growth-mb-per-hour", type=float, default=50.0)
    parser.add_argument("--max-fault-response-ms", type=float, default=1000.0)
    parser.add_argument("--max-concurrent-p99-regression-ms", type=float, default=25.0)
    parser.add_argument("--max-frame-age-ms", type=float, default=200.0)
    parser.add_argument("--max-obstacle-age-ms", type=float, default=250.0)
    parser.add_argument("--max-pose-age-ms", type=float, default=150.0)
    parser.add_argument("--require-ground-plane-evidence", action="store_true")
    parser.add_argument("--max-ground-plane-age-ms", type=float, default=150.0)
    parser.add_argument("--require-dynamic-prediction-evidence", action="store_true")
    parser.add_argument("--max-dynamic-tracking-p99-ms", type=float, default=10.0)
    parser.add_argument("--max-frame-queue-depth", type=int, default=1)
    args = parser.parse_args()
    if args.profile == "acceptance" and not args.deployment_manifest:
        raise SystemExit("acceptance requires --deployment-manifest")
    if args.profile == "acceptance" and not args.require_ground_plane_evidence:
        raise SystemExit("acceptance requires --require-ground-plane-evidence")
    if args.profile == "acceptance" and not args.require_dynamic_prediction_evidence:
        raise SystemExit("acceptance requires --require-dynamic-prediction-evidence")
    events_path = Path(args.events).resolve()
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.mode:
        modes = list(dict.fromkeys(args.mode))
    elif args.profile == "acceptance":
        modes = list(REQUIRED_MODES)
    else:
        modes = sorted({str(row["mode"]) for row in events if row.get("mode") in set(REQUIRED_MODES)})
    gates = {
        "max_p99_ms": args.max_p99_ms,
        "min_fps": args.min_fps,
        "max_drop_rate": args.max_drop_rate,
        "max_temperature_c": args.max_temperature_c,
        "max_vision_memory_mb": args.max_vision_memory_mb,
        "min_duration_s": args.min_duration_s,
        "min_vision_events": float(args.min_vision_events),
        "mode_d_min_duration_s": args.mode_d_min_duration_s,
        "max_memory_growth_mb_per_hour": args.max_memory_growth_mb_per_hour,
        "max_fault_response_ms": args.max_fault_response_ms,
        "max_concurrent_p99_regression_ms": args.max_concurrent_p99_regression_ms,
        "max_frame_age_ms": args.max_frame_age_ms,
        "max_obstacle_age_ms": args.max_obstacle_age_ms,
        "max_pose_age_ms": args.max_pose_age_ms,
        "require_ground_plane_evidence": args.require_ground_plane_evidence,
        "max_ground_plane_age_ms": args.max_ground_plane_age_ms,
        "require_dynamic_prediction_evidence": args.require_dynamic_prediction_evidence,
        "max_dynamic_tracking_p99_ms": args.max_dynamic_tracking_p99_ms,
        "max_frame_queue_depth": float(args.max_frame_queue_depth),
    }
    payload = build_report(events, modes, gates, args.profile)
    deployment_reference = None
    deployment_checks = {
        "manifest_present": args.deployment_manifest is not None,
        "all_events_bound_to_manifest": False,
    }
    if args.deployment_manifest:
        deployment_path = Path(args.deployment_manifest).resolve()
        deployment_payload = json.loads(
            deployment_path.read_text(encoding="utf-8")
        )
        validated = validate_deployment_manifest(
            deployment_payload, manifest_path=deployment_path, verify_files=True
        )
        deployment_sha = sha256_file(deployment_path)
        deployment_checks["all_events_bound_to_manifest"] = bool(events) and all(
            row.get("deployment_manifest_sha256") == deployment_sha
            for row in events
        )
        deployment_reference = {
            "path": str(deployment_path),
            "sha256": deployment_sha,
            "manifest_id": validated["manifest_id"],
        }
    if args.profile == "acceptance":
        payload["schema"] = "sanitation-s100p-acceptance/7"
        payload["evidence_scope"] = "target_vehicle"
        payload["passed"] = payload["passed"] and all(deployment_checks.values())
    else:
        payload["evidence_scope"] = "development"
    payload["deployment_manifest"] = deployment_reference
    payload["deployment_checks"] = deployment_checks
    payload["events"] = {
        "path": str(events_path),
        "sha256": sha256_file(events_path),
    }
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite S100P board acceptance: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 2)


if __name__ == "__main__":
    main()
