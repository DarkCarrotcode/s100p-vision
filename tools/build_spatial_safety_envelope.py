from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.safety import SpatialSafetyEnvelope
from tools.evaluate_map_accuracy import reproduce_target_map_acceptance


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_report(path: str | None, schema: str) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    if path is None:
        return None, None
    resolved = Path(path).resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("schema") != schema:
        raise ValueError(f"expected {schema} at {resolved}, got {payload.get('schema')!r}")
    return payload, {"path": str(resolved), "sha256": sha256(resolved)}


def nested_float(payload: dict[str, Any] | None, *path: str) -> float | None:
    value: Any = payload
    for name in path:
        if not isinstance(value, dict) or name not in value:
            return None
        value = value[name]
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"invalid non-negative metric at {'.'.join(path)}")
    return result


def build_envelope(args: argparse.Namespace) -> tuple[SpatialSafetyEnvelope, dict[str, bool]]:
    camera, camera_source = load_report(args.camera_calibration_report, "sanitation-camera-ground-calibration/1")
    map_report, map_source = load_report(args.map_acceptance_report, "sanitation-map-acceptance/2")
    if map_report is not None:
        reproduce_target_map_acceptance(map_report)
    localization, localization_source = load_report(
        args.vehicle_localization_report, "sanitation-localization-accuracy/1"
    )
    tracking, tracking_source = load_report(
        args.control_tracking_report, "sanitation-control-tracking-accuracy/1"
    )
    dynamic, dynamic_source = load_report(
        args.dynamic_response_report, "sanitation-dynamic-response/1"
    )
    camera_error = nested_float(camera, "validation", "ground_error_m", "p95")
    map_error = nested_float(map_report, "obstacle_location_error", "symmetric_p95_m")
    localization_error = nested_float(localization, "position_error_m", "p95")
    if localization_error is None:
        localization_error = args.vehicle_localization_error
    tracking_error = nested_float(tracking, "cross_track_error_m", "p95")
    if tracking_error is None:
        tracking_error = args.control_tracking_error
    # The independent map metric is end-to-end and already contains projection
    # and localization. Attribute only its residual to perception so the
    # additive envelope below does not count localization twice.
    perception_candidates = [float(args.perception_mapping_error)]
    if camera_error is not None:
        perception_candidates.append(camera_error)
    if map_error is not None:
        perception_candidates.append(max(0.0, map_error - localization_error))
    perception_error = max(perception_candidates)
    maximum_dynamic_speed = nested_float(dynamic, "maximum_dynamic_obstacle_speed_mps")
    obstacle_age = nested_float(dynamic, "maximum_obstacle_age_s")
    reaction_time = nested_float(dynamic, "reaction_time_s", "p95")
    braking_time = nested_float(dynamic, "braking_time_s", "p95")
    vehicle_stop_distance = nested_float(dynamic, "vehicle_stop_distance_m", "p95")
    maximum_dynamic_speed = args.maximum_dynamic_obstacle_speed if maximum_dynamic_speed is None else maximum_dynamic_speed
    obstacle_age = args.maximum_obstacle_age if obstacle_age is None else obstacle_age
    reaction_time = args.reaction_time if reaction_time is None else reaction_time
    braking_time = args.braking_time if braking_time is None else braking_time
    vehicle_stop_distance = args.vehicle_stop_distance if vehicle_stop_distance is None else vehicle_stop_distance
    dynamic_allowance = (
        maximum_dynamic_speed * (obstacle_age + reaction_time + braking_time)
        + vehicle_stop_distance
    )
    checks = {
        "camera_calibration_qualified": camera is not None and bool(camera.get("qualified", False)) and camera.get("evidence_scope") == "target_vehicle",
        "independent_map_acceptance_passed": map_report is not None and bool(map_report.get("passed", False)) and map_report.get("evidence_scope") == "target_vehicle",
        "localization_error_measured": localization is not None and bool(localization.get("qualified", False)) and localization.get("evidence_scope") == "target_vehicle",
        "control_tracking_error_measured": tracking is not None and bool(tracking.get("qualified", False)) and tracking.get("evidence_scope") == "target_vehicle",
        "dynamic_response_measured": dynamic is not None and bool(dynamic.get("qualified", False)) and dynamic.get("evidence_scope") == "target_vehicle" and (
            maximum_dynamic_speed > 0.0 and obstacle_age > 0.0
            and reaction_time >= 0.0 and braking_time > 0.0 and vehicle_stop_distance > 0.0
        ),
    }
    sources: dict[str, Any] = {}
    if camera_source:
        sources["camera_calibration"] = camera_source
    if map_source:
        sources["map_acceptance"] = map_source
    if localization_source:
        sources["vehicle_localization_error"] = localization_source
    if tracking_source:
        sources["control_tracking_error"] = tracking_source
    if dynamic_source:
        sources["dynamic_response"] = dynamic_source
    envelope = SpatialSafetyEnvelope(
        vehicle_radius_m=args.vehicle_radius,
        safety_margin_m=args.safety_margin,
        perception_mapping_error_m=perception_error,
        vehicle_localization_error_m=localization_error,
        control_tracking_error_m=tracking_error,
        dynamic_motion_allowance_m=dynamic_allowance,
        provenance={
            "sources": sources,
            "perception_error_rule": "max(fallback, camera_ground_p95, map_location_p95 - localization_p95)",
            "dynamic_motion_rule": "dynamic_speed_mps * (obstacle_age_s + reaction_s + braking_s) + vehicle_stop_distance_m",
            "dynamic_motion_inputs": {
                "maximum_speed_mps": maximum_dynamic_speed,
                "maximum_obstacle_age_s": obstacle_age,
                "reaction_time_s": reaction_time,
                "braking_time_s": braking_time,
                "vehicle_stop_distance_m": vehicle_stop_distance,
            },
            "qualification_checks": checks,
            "qualified_for_target_vehicle": all(checks.values()),
        },
    )
    return envelope, checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one auditable spatial clearance envelope for planning and route validation")
    parser.add_argument("--output", required=True, help="New JSON path; existing output is never overwritten")
    parser.add_argument("--vehicle-radius", type=float, required=True)
    parser.add_argument("--safety-margin", type=float, required=True)
    parser.add_argument("--camera-calibration-report")
    parser.add_argument("--map-acceptance-report")
    parser.add_argument("--perception-mapping-error", type=float, default=0.0, help="Fallback only when no report is supplied")
    parser.add_argument("--vehicle-localization-error", type=float, default=0.0, help="Fallback for smoke tests")
    parser.add_argument("--vehicle-localization-report")
    parser.add_argument("--control-tracking-error", type=float, default=0.0, help="Fallback for smoke tests")
    parser.add_argument("--control-tracking-report")
    parser.add_argument("--maximum-dynamic-obstacle-speed", type=float, default=0.0, help="Fallback for smoke tests")
    parser.add_argument("--maximum-obstacle-age", type=float, default=0.25)
    parser.add_argument("--reaction-time", type=float, default=0.0)
    parser.add_argument("--braking-time", type=float, default=0.0)
    parser.add_argument("--vehicle-stop-distance", type=float, default=0.0, help="Fallback P95 stop distance for smoke tests")
    parser.add_argument("--dynamic-response-report")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing safety envelope: {output}")
    envelope, checks = build_envelope(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(envelope.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "qualified_for_target_vehicle": all(checks.values()), **envelope.to_dict()}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if all(checks.values()) else 2)


if __name__ == "__main__":
    main()
