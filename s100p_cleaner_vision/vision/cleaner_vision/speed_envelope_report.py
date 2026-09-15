from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .speed_governor import PerceptionSpeedGovernor, SpeedGovernorConfig


REPORT_SCHEMA = "cleaner.vision-speed-envelope-evidence/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_speed_envelope_report(
    profile_path: str | Path,
    *,
    distances_m: Iterable[float] = (0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0),
    closing_speeds_mps: Iterable[float] = (0.0, 0.8),
    fresh_observation_age_s: float = 0.05,
) -> dict[str, Any]:
    """Build deterministic, non-motion evidence for the flat-ground speed gate."""

    profile = Path(profile_path).resolve()
    config = SpeedGovernorConfig.load(profile)
    governor = PerceptionSpeedGovernor(config)
    distances = tuple(float(value) for value in distances_m)
    closing_speeds = tuple(float(value) for value in closing_speeds_mps)
    if not distances or any(value < 0.0 for value in distances):
        raise ValueError("distances_m must contain nonnegative values")
    if not closing_speeds or any(value < 0.0 for value in closing_speeds):
        raise ValueError("closing_speeds_mps must contain nonnegative values")
    if fresh_observation_age_s < 0.0 or fresh_observation_age_s > config.maximum_observation_age_s:
        raise ValueError("fresh observation age must be inside the profile freshness window")

    rows: list[dict[str, Any]] = []
    for closing_speed in closing_speeds:
        previous_cap = -1.0
        for distance in distances:
            decision = governor.decide(
                nearest_obstacle_distance_m=distance,
                obstacle_closing_speed_mps=closing_speed,
                observation_age_s=fresh_observation_age_s,
                camera_calibration_qualified=True,
                perception_profile_qualified=True,
                braking_profile_qualified=True,
                independent_collision_sensor_ready=True,
            )
            cap = decision.engineering_preview_speed_cap_mps
            if cap + 1e-12 < previous_cap:
                raise AssertionError("speed cap must not fall as obstacle distance increases")
            if (
                cap > 0.0
                and
                decision.required_distance_at_preview_cap_m is not None
                and decision.required_distance_at_preview_cap_m > distance + 1e-9
            ):
                raise AssertionError("preview cap violates the stopping-distance inequality")
            previous_cap = cap
            rows.append(decision.to_dict())

    stale_age = config.maximum_observation_age_s + 0.001
    stale = governor.decide(
        nearest_obstacle_distance_m=max(distances),
        obstacle_closing_speed_mps=min(closing_speeds),
        observation_age_s=stale_age,
        camera_calibration_qualified=True,
        perception_profile_qualified=True,
        braking_profile_qualified=True,
        independent_collision_sensor_ready=True,
    )
    unavailable = governor.decide(
        nearest_obstacle_distance_m=None,
        obstacle_closing_speed_mps=min(closing_speeds),
        observation_age_s=fresh_observation_age_s,
        camera_calibration_qualified=True,
        perception_profile_qualified=True,
        braking_profile_qualified=True,
        independent_collision_sensor_ready=True,
    )
    target_vehicle_candidate = governor.decide(
        nearest_obstacle_distance_m=3.0,
        obstacle_closing_speed_mps=0.8,
        observation_age_s=fresh_observation_age_s,
        camera_calibration_qualified=False,
        perception_profile_qualified=False,
        braking_profile_qualified=False,
        independent_collision_sensor_ready=False,
    )

    if stale.enforced_speed_cap_mps != 0.0 or "obstacle_observation_stale" not in stale.fail_closed_reasons:
        raise AssertionError("stale observation must fail closed")
    if unavailable.enforced_speed_cap_mps != 0.0 or "obstacle_distance_unavailable" not in unavailable.fail_closed_reasons:
        raise AssertionError("missing distance must fail closed")
    if target_vehicle_candidate.enforced_speed_cap_mps != 0.0:
        raise AssertionError("unqualified target-vehicle gates must enforce zero")

    return {
        "schema": REPORT_SCHEMA,
        "scope": "flat_ground_2d_obstacle_speed_envelope",
        "profile": {
            "path": profile.name,
            "sha256": _sha256(profile),
            "parameters": {
                "perception_rate_hz": config.perception_rate_hz,
                "perception_p99_s": config.perception_p99_s,
                "command_latency_s": config.command_latency_s,
                "braking_deceleration_mps2": config.braking_deceleration_mps2,
                "fixed_clearance_m": config.fixed_clearance_m,
                "maximum_cruise_speed_mps": config.maximum_cruise_speed_mps,
                "maximum_observation_age_s": config.maximum_observation_age_s,
            },
        },
        "fresh_observation_age_s": fresh_observation_age_s,
        "fresh_envelope": rows,
        "fail_closed_cases": {
            "stale_observation": stale.to_dict(),
            "distance_unavailable": unavailable.to_dict(),
            "current_unqualified_target_vehicle": target_vehicle_candidate.to_dict(),
        },
        "assertions": {
            "cap_non_decreasing_with_distance": True,
            "closing_obstacle_never_increases_cap": all(
                rows[index]["engineering_preview_speed_cap_mps"]
                >= rows[index + len(distances)]["engineering_preview_speed_cap_mps"]
                for index in range(len(distances))
            ) if len(closing_speeds) >= 2 else True,
            "stopping_distance_inequality_satisfied": True,
            "unavoidable_closing_intrusion_returns_zero_speed": all(
                row["engineering_preview_speed_cap_mps"] == 0.0
                for row in rows
                if row["required_distance_at_preview_cap_m"] is not None
                and row["required_distance_at_preview_cap_m"]
                > row["nearest_obstacle_distance_m"] + 1e-9
            ),
            "stale_observation_enforces_zero": True,
            "missing_distance_enforces_zero": True,
            "unqualified_target_vehicle_enforces_zero": True,
        },
        "limitations": {
            "public_image_single_camera_latency_only": True,
            "command_latency_is_engineering_placeholder": True,
            "braking_curve_is_engineering_placeholder": True,
            "three_camera_validated": False,
            "target_vehicle_validated": False,
            "motion_authorized": False,
            "controller_commands_exposed": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a deterministic fail-closed speed envelope report")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = build_speed_envelope_report(args.profile)
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        temporary.replace(output)
    print(text, end="")


if __name__ == "__main__":
    main()
