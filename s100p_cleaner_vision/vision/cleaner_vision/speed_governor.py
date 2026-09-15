from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


DECISION_SCHEMA = "cleaner.vision-speed-governor-decision/1.0"
PROFILE_SCHEMA = "cleaner.vision-speed-governor-profile/1.0"


@dataclass(frozen=True)
class SpeedGovernorConfig:
    perception_rate_hz: float
    perception_p99_s: float
    command_latency_s: float
    braking_deceleration_mps2: float
    fixed_clearance_m: float
    maximum_cruise_speed_mps: float
    maximum_observation_age_s: float
    provenance: Mapping[str, Any]

    def validate(self) -> None:
        positive = (
            "perception_rate_hz",
            "braking_deceleration_mps2",
            "maximum_cruise_speed_mps",
            "maximum_observation_age_s",
        )
        nonnegative = (
            "perception_p99_s", "command_latency_s", "fixed_clearance_m",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name in nonnegative:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be an object")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SpeedGovernorConfig":
        if payload.get("schema") != PROFILE_SCHEMA:
            raise ValueError(f"profile schema must be {PROFILE_SCHEMA}")
        expected = {
            "schema", "perception_rate_hz", "perception_p99_s",
            "command_latency_s", "braking_deceleration_mps2",
            "fixed_clearance_m", "maximum_cruise_speed_mps",
            "maximum_observation_age_s", "provenance", "qualification",
        }
        if set(payload) != expected:
            raise ValueError("speed governor profile fields do not match the versioned contract")
        config = cls(
            perception_rate_hz=float(payload["perception_rate_hz"]),
            perception_p99_s=float(payload["perception_p99_s"]),
            command_latency_s=float(payload["command_latency_s"]),
            braking_deceleration_mps2=float(payload["braking_deceleration_mps2"]),
            fixed_clearance_m=float(payload["fixed_clearance_m"]),
            maximum_cruise_speed_mps=float(payload["maximum_cruise_speed_mps"]),
            maximum_observation_age_s=float(payload["maximum_observation_age_s"]),
            provenance=dict(payload["provenance"]),
        )
        config.validate()
        qualification = payload["qualification"]
        if not isinstance(qualification, Mapping) or qualification.get("motion_authorized") is not False:
            raise ValueError("candidate speed profile must explicitly keep motion unauthorized")
        return config

    @classmethod
    def load(cls, path: str | Path) -> "SpeedGovernorConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class SpeedGovernorDecision:
    engineering_preview_speed_cap_mps: float
    enforced_speed_cap_mps: float
    nearest_obstacle_distance_m: float | None
    obstacle_closing_speed_mps: float
    observation_age_s: float
    reaction_latency_s: float
    fixed_clearance_m: float
    required_distance_at_preview_cap_m: float | None
    fail_closed_reasons: tuple[str, ...]
    ready_for_external_motion_gate: bool
    motion_authorized: bool = False

    def validate(self) -> None:
        nonnegative = (
            self.engineering_preview_speed_cap_mps,
            self.enforced_speed_cap_mps,
            self.obstacle_closing_speed_mps,
            self.observation_age_s,
            self.reaction_latency_s,
            self.fixed_clearance_m,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("speed governor decision values must be finite and nonnegative")
        if self.nearest_obstacle_distance_m is not None and (
            not math.isfinite(self.nearest_obstacle_distance_m)
            or self.nearest_obstacle_distance_m < 0.0
        ):
            raise ValueError("speed governor distance must be finite and nonnegative")
        if self.required_distance_at_preview_cap_m is not None and (
            not math.isfinite(self.required_distance_at_preview_cap_m)
            or self.required_distance_at_preview_cap_m < 0.0
        ):
            raise ValueError("required stopping distance must be finite and nonnegative")
        if self.enforced_speed_cap_mps > self.engineering_preview_speed_cap_mps + 1e-12:
            raise ValueError("enforced speed cap cannot exceed engineering preview cap")
        if self.fail_closed_reasons and self.enforced_speed_cap_mps != 0.0:
            raise ValueError("a failed speed gate must enforce zero speed")
        if self.ready_for_external_motion_gate == bool(self.fail_closed_reasons):
            raise ValueError("speed readiness and fail-closed reasons are inconsistent")
        if self.motion_authorized is not False:
            raise ValueError("speed governor never authorizes motion")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload = asdict(self)
        payload["schema"] = DECISION_SCHEMA
        payload["fail_closed_reasons"] = list(self.fail_closed_reasons)
        return payload


def required_stopping_distance_m(
    speed_mps: float,
    *,
    reaction_latency_s: float,
    braking_deceleration_mps2: float,
    obstacle_closing_speed_mps: float = 0.0,
    fixed_clearance_m: float = 0.0,
) -> float:
    values = (
        speed_mps, reaction_latency_s, braking_deceleration_mps2,
        obstacle_closing_speed_mps, fixed_clearance_m,
    )
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("stopping-distance inputs must be finite")
    if speed_mps < 0.0 or reaction_latency_s < 0.0 or obstacle_closing_speed_mps < 0.0 or fixed_clearance_m < 0.0:
        raise ValueError("speed, latency, closing speed and clearance must be nonnegative")
    if braking_deceleration_mps2 <= 0.0:
        raise ValueError("braking deceleration must be positive")
    braking_time_s = speed_mps / braking_deceleration_mps2
    return (
        fixed_clearance_m
        + speed_mps * reaction_latency_s
        + speed_mps * speed_mps / (2.0 * braking_deceleration_mps2)
        + obstacle_closing_speed_mps * (reaction_latency_s + braking_time_s)
    )


class PerceptionSpeedGovernor:
    """Translate perception freshness and obstacle range into a speed cap.

    The engineering preview solves the stopping-distance inequality exactly.
    The enforced cap remains zero until every external target-vehicle gate is
    explicitly supplied.  Even then this component never authorizes motion;
    it only becomes eligible for a separate arming/MCU safety gate.
    """

    def __init__(self, config: SpeedGovernorConfig) -> None:
        config.validate()
        self.config = config

    def _preview_cap(self, distance_m: float, closing_speed_mps: float, latency_s: float) -> float:
        available = distance_m - self.config.fixed_clearance_m
        # The obstacle can consume this much range before the vehicle even
        # begins to decelerate.
        available_after_reaction = available - closing_speed_mps * latency_s
        if available_after_reaction <= 0.0:
            return 0.0
        deceleration = self.config.braking_deceleration_mps2
        linear = latency_s + closing_speed_mps / deceleration
        discriminant = linear * linear + 2.0 * available_after_reaction / deceleration
        safe = deceleration * (-linear + math.sqrt(max(0.0, discriminant)))
        return min(self.config.maximum_cruise_speed_mps, max(0.0, safe))

    def decide(
        self,
        *,
        nearest_obstacle_distance_m: float | None,
        obstacle_closing_speed_mps: float,
        observation_age_s: float,
        camera_calibration_qualified: bool,
        perception_profile_qualified: bool,
        braking_profile_qualified: bool,
        independent_collision_sensor_ready: bool,
    ) -> SpeedGovernorDecision:
        if not math.isfinite(observation_age_s) or observation_age_s < 0.0:
            raise ValueError("observation_age_s must be nonnegative and finite")
        if not math.isfinite(obstacle_closing_speed_mps) or obstacle_closing_speed_mps < 0.0:
            raise ValueError("obstacle_closing_speed_mps must be nonnegative and finite")
        reasons = []
        if nearest_obstacle_distance_m is None:
            reasons.append("obstacle_distance_unavailable")
            distance = None
        else:
            distance = float(nearest_obstacle_distance_m)
            if not math.isfinite(distance) or distance < 0.0:
                raise ValueError("nearest_obstacle_distance_m must be nonnegative and finite")
        if observation_age_s > self.config.maximum_observation_age_s:
            reasons.append("obstacle_observation_stale")
        gates = {
            "camera_calibration_unqualified": camera_calibration_qualified,
            "perception_profile_unqualified": perception_profile_qualified,
            "braking_profile_unqualified": braking_profile_qualified,
            "independent_collision_sensor_unavailable": independent_collision_sensor_ready,
        }
        reasons.extend(name for name, passed in gates.items() if not passed)
        reaction = (
            1.0 / self.config.perception_rate_hz
            + self.config.perception_p99_s
            + self.config.command_latency_s
            + observation_age_s
        )
        preview = (
            0.0 if distance is None or "obstacle_observation_stale" in reasons
            else self._preview_cap(distance, obstacle_closing_speed_mps, reaction)
        )
        required = (
            required_stopping_distance_m(
                preview,
                reaction_latency_s=reaction,
                braking_deceleration_mps2=self.config.braking_deceleration_mps2,
                obstacle_closing_speed_mps=obstacle_closing_speed_mps,
                fixed_clearance_m=self.config.fixed_clearance_m,
            )
            if distance is not None else None
        )
        ready = not reasons
        decision = SpeedGovernorDecision(
            engineering_preview_speed_cap_mps=preview,
            enforced_speed_cap_mps=preview if ready else 0.0,
            nearest_obstacle_distance_m=distance,
            obstacle_closing_speed_mps=obstacle_closing_speed_mps,
            observation_age_s=observation_age_s,
            reaction_latency_s=reaction,
            fixed_clearance_m=self.config.fixed_clearance_m,
            required_distance_at_preview_cap_m=required,
            fail_closed_reasons=tuple(reasons),
            ready_for_external_motion_gate=ready,
            motion_authorized=False,
        )
        decision.validate()
        return decision


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a fail-closed perception speed cap")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--distance-m", type=float)
    parser.add_argument("--closing-speed-mps", type=float, default=0.0)
    parser.add_argument("--observation-age-s", type=float, default=0.0)
    parser.add_argument("--all-target-vehicle-gates", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    governor = PerceptionSpeedGovernor(SpeedGovernorConfig.load(args.profile))
    qualified = bool(args.all_target_vehicle_gates)
    result = governor.decide(
        nearest_obstacle_distance_m=args.distance_m,
        obstacle_closing_speed_mps=args.closing_speed_mps,
        observation_age_s=args.observation_age_s,
        camera_calibration_qualified=qualified,
        perception_profile_qualified=qualified,
        braking_profile_qualified=qualified,
        independent_collision_sensor_ready=qualified,
    )
    text = json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(output)
    print(text, end="")


if __name__ == "__main__":
    main()
