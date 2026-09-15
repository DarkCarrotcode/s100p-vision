from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


ROLES = ("obstacle", "search", "refine", "leaf", "surface")
MODES = ("nominal", "degraded", "critical")


@dataclass(frozen=True)
class ComputeSchedulerConfig:
    nominal_fps: tuple[float, ...] = (15.0, 10.0, 5.0, 0.0, 2.5)
    degraded_fps: tuple[float, ...] = (15.0, 7.5, 2.0, 0.0, 1.0)
    critical_fps: tuple[float, ...] = (15.0, 5.0, 0.0, 0.0, 0.0)
    maximum_jobs_per_frame: int = 3
    maximum_input_age_ms: float = 150.0
    cycle_deadline_ms: float = 100.0
    degrade_after_misses: int = 3
    critical_after_misses: int = 6
    recover_after_good_cycles: int = 10
    maximum_auxiliary_speed_mps: float = 0.60
    maximum_speed_sample_age_ms: float = 150.0
    maximum_obstacle_travel_per_sample_m: float = 0.10
    maximum_supported_speed_mps: float = 5.0

    def validate(self) -> None:
        for rates in (self.nominal_fps, self.degraded_fps, self.critical_fps):
            if len(rates) != len(ROLES):
                raise ValueError("each scheduler rate tuple must match model roles")
            if any(not math.isfinite(rate) or rate < 0.0 for rate in rates):
                raise ValueError("model rates must be finite and nonnegative")
        if self.nominal_fps[0] <= 0.0 or self.nominal_fps[1] <= 0.0:
            raise ValueError("nominal obstacle and search rates must be positive")
        if self.degraded_fps[0] < self.nominal_fps[0] or self.critical_fps[0] < self.nominal_fps[0]:
            raise ValueError("overload modes must not reduce obstacle rate")
        if not 1 <= self.maximum_jobs_per_frame <= len(ROLES):
            raise ValueError("maximum_jobs_per_frame is invalid")
        if (
            not math.isfinite(self.maximum_input_age_ms)
            or self.maximum_input_age_ms <= 0.0
            or not math.isfinite(self.cycle_deadline_ms)
            or self.cycle_deadline_ms <= 0.0
        ):
            raise ValueError("scheduler age and deadline must be positive")
        if not 1 <= self.degrade_after_misses < self.critical_after_misses:
            raise ValueError("miss thresholds must satisfy 1 <= degrade < critical")
        if self.recover_after_good_cycles < 1:
            raise ValueError("recover_after_good_cycles must be positive")
        speed_limits = (
            self.maximum_auxiliary_speed_mps,
            self.maximum_speed_sample_age_ms,
            self.maximum_obstacle_travel_per_sample_m,
            self.maximum_supported_speed_mps,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in speed_limits):
            raise ValueError("scheduler speed limits must be positive and finite")
        if self.maximum_auxiliary_speed_mps > self.maximum_supported_speed_mps:
            raise ValueError("auxiliary speed limit cannot exceed supported speed")


@dataclass(frozen=True)
class ScheduledFrame:
    frame_seq: int
    capture_monotonic_ns: int
    payload: Any
    vehicle_speed_mps: float | None = None
    speed_sample_monotonic_ns: int | None = None


@dataclass(frozen=True)
class ComputeDecision:
    frame: ScheduledFrame | None
    roles: tuple[str, ...]
    mode: str
    frame_age_ms: float | None
    stale_frame_dropped: bool
    candidate_triggered: bool
    motion_authorized: bool = False
    vehicle_speed_mps: float | None = None
    speed_sample_age_ms: float | None = None
    speed_sample_stale: bool = False
    optional_models_suppressed_for_speed: bool = False
    required_obstacle_fps: float | None = None
    obstacle_rate_speed_assumption_mps: float | None = None
    obstacle_distance_since_last_sample_m: float | None = None
    obstacle_spatial_sampling_met: bool | None = None


class AdaptiveComputeScheduler:
    """Queue-one, latency-adaptive scheduler for concurrent edge inference.

    Obstacle inference is never degraded. Search rate is reduced only after
    repeated deadline misses. Refinement and surface work require a current
    candidate and are disabled first. The output can never authorize motion;
    it is a compute decision, not a vehicle safety state.
    """

    def __init__(self, config: ComputeSchedulerConfig | None = None) -> None:
        self.config = config or ComputeSchedulerConfig()
        self.config.validate()
        self.mode = "nominal"
        self._pending: ScheduledFrame | None = None
        self._last_capture_ns = -1
        self._last_frame_seq = -1
        self._last_dispatch_ns = {role: None for role in ROLES}
        self._last_obstacle_capture_ns: int | None = None
        self._last_speed_policy = {
            "vehicle_speed_mps": None,
            "speed_sample_age_ms": None,
            "speed_sample_stale": False,
            "optional_models_suppressed_for_speed": False,
            "required_obstacle_fps": None,
            "obstacle_rate_speed_assumption_mps": None,
            "obstacle_distance_since_last_sample_m": None,
            "obstacle_spatial_sampling_met": None,
        }
        self._misses = 0
        self._good = 0
        self._statistics = {
            "captured": 0,
            "replaced_pending": 0,
            "stale_dropped": 0,
            "cycles": 0,
            "deadline_misses": 0,
            "mode_transitions": 0,
            "speed_suppressed_cycles": 0,
            "obstacle_spatial_sampling_violations": 0,
            "dispatches": {role: 0 for role in ROLES},
        }

    def submit(self, frame: ScheduledFrame) -> None:
        if (
            not isinstance(frame.frame_seq, int)
            or isinstance(frame.frame_seq, bool)
            or frame.frame_seq <= self._last_frame_seq
        ):
            raise ValueError("scheduled frame_seq must strictly increase")
        if (
            not isinstance(frame.capture_monotonic_ns, int)
            or isinstance(frame.capture_monotonic_ns, bool)
            or frame.capture_monotonic_ns <= self._last_capture_ns
        ):
            raise ValueError("scheduled capture clock must strictly increase")
        if (frame.vehicle_speed_mps is None) != (frame.speed_sample_monotonic_ns is None):
            raise ValueError("vehicle speed and its sample clock must be supplied together")
        if frame.vehicle_speed_mps is not None:
            if (
                not isinstance(frame.vehicle_speed_mps, (int, float))
                or isinstance(frame.vehicle_speed_mps, bool)
                or not math.isfinite(float(frame.vehicle_speed_mps))
                or abs(float(frame.vehicle_speed_mps))
                > self.config.maximum_supported_speed_mps
            ):
                raise ValueError("scheduled vehicle speed is invalid or unsupported")
            if (
                not isinstance(frame.speed_sample_monotonic_ns, int)
                or isinstance(frame.speed_sample_monotonic_ns, bool)
                or frame.speed_sample_monotonic_ns < 0
                or frame.speed_sample_monotonic_ns > frame.capture_monotonic_ns
            ):
                raise ValueError("speed sample clock must not follow frame capture")
        if self._pending is not None:
            self._statistics["replaced_pending"] += 1
        self._pending = frame
        self._last_frame_seq = frame.frame_seq
        self._last_capture_ns = frame.capture_monotonic_ns
        self._statistics["captured"] += 1

    def _rates(self, vehicle_speed_mps: float | None = None) -> dict[str, float]:
        values = {
            "nominal": self.config.nominal_fps,
            "degraded": self.config.degraded_fps,
            "critical": self.config.critical_fps,
        }[self.mode]
        rates = dict(zip(ROLES, values))
        if vehicle_speed_mps is not None:
            rates["obstacle"] = max(
                rates["obstacle"],
                abs(vehicle_speed_mps)
                / self.config.maximum_obstacle_travel_per_sample_m,
            )
        return rates

    def _urgency(self, role: str, now_ns: int, rate: float) -> float:
        if rate <= 0.0:
            return -math.inf
        last = self._last_dispatch_ns[role]
        if last is None:
            return math.inf
        return (now_ns - last) / 1_000_000_000.0 * rate

    def schedule(
        self,
        now_monotonic_ns: int,
        *,
        candidate_present: bool,
    ) -> ComputeDecision:
        if (
            not isinstance(now_monotonic_ns, int)
            or isinstance(now_monotonic_ns, bool)
            or now_monotonic_ns < 0
        ):
            raise ValueError("scheduler now clock is invalid")
        frame = self._pending
        self._pending = None
        if frame is None:
            return ComputeDecision(None, (), self.mode, None, False, candidate_present)
        age_ms = (now_monotonic_ns - frame.capture_monotonic_ns) / 1_000_000.0
        if age_ms < 0.0:
            raise ValueError("scheduler now precedes frame capture")
        if age_ms > self.config.maximum_input_age_ms:
            self._statistics["stale_dropped"] += 1
            return ComputeDecision(None, (), self.mode, age_ms, True, candidate_present)

        speed = (
            None
            if frame.vehicle_speed_mps is None
            else abs(float(frame.vehicle_speed_mps))
        )
        speed_age_ms = (
            None
            if frame.speed_sample_monotonic_ns is None
            else (now_monotonic_ns - frame.speed_sample_monotonic_ns) / 1_000_000.0
        )
        speed_stale = (
            speed_age_ms is not None
            and speed_age_ms > self.config.maximum_speed_sample_age_ms
        )
        suppress_optional = bool(
            speed is not None
            and (speed_stale or speed > self.config.maximum_auxiliary_speed_mps)
        )
        rate_speed_assumption = (
            self.config.maximum_supported_speed_mps if speed_stale else speed
        )
        rates = self._rates(rate_speed_assumption)
        urgency_by_role: dict[str, float] = {}
        for priority, role in enumerate(ROLES):
            urgency = self._urgency(role, now_monotonic_ns, rates[role])
            if urgency >= 1.0 or urgency == math.inf:
                urgency_by_role[role] = urgency
        if suppress_optional:
            for role in ("refine", "leaf", "surface"):
                urgency_by_role.pop(role, None)
            self._statistics["speed_suppressed_cycles"] += 1
        if not candidate_present:
            urgency_by_role.pop("refine", None)
        leaf_surface_bundle_due = (
            "leaf" in urgency_by_role and "surface" in urgency_by_role
        )
        if not candidate_present and not leaf_surface_bundle_due:
            urgency_by_role.pop("surface", None)

        selected_list: list[str] = []
        if "obstacle" in urgency_by_role:
            selected_list.append("obstacle")
        # A leaf patch is not a valid sweep target without same-frame
        # traversable-surface evidence. Prefer the atomic LEAF+SURFACE pair
        # over SEARCH on that cycle so the default three-job budget remains
        # OBSTACLE + LEAF + SURFACE. SEARCH stays due and runs next cycle.
        if (
            leaf_surface_bundle_due
            and len(selected_list) + 2 <= self.config.maximum_jobs_per_frame
        ):
            selected_list.extend(("leaf", "surface"))
            selected = tuple(selected_list)
            for role in selected:
                self._last_dispatch_ns[role] = now_monotonic_ns
                self._statistics["dispatches"][role] += 1
            decision = self._decision_with_speed_policy(
                frame=frame,
                roles=selected,
                age_ms=age_ms,
                candidate_present=candidate_present,
                speed=speed,
                speed_age_ms=speed_age_ms,
                speed_stale=speed_stale,
                suppress_optional=suppress_optional,
                required_obstacle_fps=rates["obstacle"],
                rate_speed_assumption=rate_speed_assumption,
            )
            return decision
        optional = sorted(
            (role for role in ("refine", "surface") if role in urgency_by_role),
            key=lambda role: (-urgency_by_role[role], ROLES.index(role)),
        )
        # REFINE/SURFACE bbox evidence is only meaningful on a frame that also
        # ran SEARCH. Force the anchor when optional work is due; if the job
        # budget cannot fit both, skip optional work instead of cross-frame
        # fusion. Default capacity 3 fits OBSTACLE + SEARCH + one auxiliary.
        if "search" in urgency_by_role or optional:
            if len(selected_list) < self.config.maximum_jobs_per_frame:
                selected_list.append("search")
        for role in optional:
            if "search" not in selected_list:
                continue
            if len(selected_list) >= self.config.maximum_jobs_per_frame:
                break
            selected_list.append(role)
        selected = tuple(selected_list)
        for role in selected:
            self._last_dispatch_ns[role] = now_monotonic_ns
            self._statistics["dispatches"][role] += 1
        return self._decision_with_speed_policy(
            frame=frame,
            roles=selected,
            age_ms=age_ms,
            candidate_present=candidate_present,
            speed=speed,
            speed_age_ms=speed_age_ms,
            speed_stale=speed_stale,
            suppress_optional=suppress_optional,
            required_obstacle_fps=rates["obstacle"],
            rate_speed_assumption=rate_speed_assumption,
        )

    def _decision_with_speed_policy(
        self,
        *,
        frame: ScheduledFrame,
        roles: tuple[str, ...],
        age_ms: float,
        candidate_present: bool,
        speed: float | None,
        speed_age_ms: float | None,
        speed_stale: bool,
        suppress_optional: bool,
        required_obstacle_fps: float,
        rate_speed_assumption: float | None,
    ) -> ComputeDecision:
        distance = None
        sampling_met = None
        if "obstacle" in roles:
            if speed_stale:
                # Once speed evidence is stale, the travelled distance is
                # unknowable.  Request the maximum supported obstacle rate
                # above and refuse to claim that spatial cadence was met.
                sampling_met = False
                self._statistics["obstacle_spatial_sampling_violations"] += 1
            elif speed is not None and self._last_obstacle_capture_ns is not None:
                distance = (
                    frame.capture_monotonic_ns - self._last_obstacle_capture_ns
                ) / 1_000_000_000.0 * speed
                sampling_met = (
                    distance
                    <= self.config.maximum_obstacle_travel_per_sample_m + 1e-12
                )
                if not sampling_met:
                    self._statistics["obstacle_spatial_sampling_violations"] += 1
            self._last_obstacle_capture_ns = frame.capture_monotonic_ns
        self._last_speed_policy = {
            "vehicle_speed_mps": speed,
            "speed_sample_age_ms": speed_age_ms,
            "speed_sample_stale": speed_stale,
            "optional_models_suppressed_for_speed": suppress_optional,
            "required_obstacle_fps": required_obstacle_fps,
            "obstacle_rate_speed_assumption_mps": rate_speed_assumption,
            "obstacle_distance_since_last_sample_m": distance,
            "obstacle_spatial_sampling_met": sampling_met,
        }
        return ComputeDecision(
            frame=frame,
            roles=roles,
            mode=self.mode,
            frame_age_ms=age_ms,
            stale_frame_dropped=False,
            candidate_triggered=candidate_present,
            vehicle_speed_mps=speed,
            speed_sample_age_ms=speed_age_ms,
            speed_sample_stale=speed_stale,
            optional_models_suppressed_for_speed=suppress_optional,
            required_obstacle_fps=required_obstacle_fps,
            obstacle_rate_speed_assumption_mps=rate_speed_assumption,
            obstacle_distance_since_last_sample_m=distance,
            obstacle_spatial_sampling_met=sampling_met,
        )

    def observe_cycle(self, elapsed_ms: float, *, success: bool = True) -> str:
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError("cycle elapsed_ms must be finite and nonnegative")
        missed = not success or elapsed_ms > self.config.cycle_deadline_ms
        self._statistics["cycles"] += 1
        if missed:
            self._statistics["deadline_misses"] += 1
            self._misses += 1
            self._good = 0
            target = (
                "critical" if self._misses >= self.config.critical_after_misses
                else "degraded" if self._misses >= self.config.degrade_after_misses
                else self.mode
            )
            if MODES.index(target) > MODES.index(self.mode):
                self.mode = target
                self._statistics["mode_transitions"] += 1
        else:
            self._misses = 0
            self._good += 1
            if self.mode != "nominal" and self._good >= self.config.recover_after_good_cycles:
                self.mode = MODES[MODES.index(self.mode) - 1]
                self._good = 0
                self._statistics["mode_transitions"] += 1
        return self.mode

    def report(self) -> dict[str, Any]:
        active_rates = self._rates()
        if self._last_speed_policy["required_obstacle_fps"] is not None:
            active_rates["obstacle"] = self._last_speed_policy["required_obstacle_fps"]
        return {
            "schema": "cleaner.vision-compute-scheduler/1.1",
            "mode": self.mode,
            "queue_depth": int(self._pending is not None),
            "active_rates_fps": active_rates,
            "maximum_jobs_per_frame": self.config.maximum_jobs_per_frame,
            "auxiliary_requires_same_frame_search": True,
            "speed_policy": {
                "maximum_auxiliary_speed_mps": self.config.maximum_auxiliary_speed_mps,
                "maximum_speed_sample_age_ms": self.config.maximum_speed_sample_age_ms,
                "maximum_obstacle_travel_per_sample_m": self.config.maximum_obstacle_travel_per_sample_m,
                "maximum_supported_speed_mps": self.config.maximum_supported_speed_mps,
                **self._last_speed_policy,
            },
            "motion_authorized": False,
            "statistics": {
                **self._statistics,
                "dispatches": dict(self._statistics["dispatches"]),
            },
        }
