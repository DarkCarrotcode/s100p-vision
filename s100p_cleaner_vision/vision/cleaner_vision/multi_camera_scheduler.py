from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


CAMERA_ROLES = ("front_left", "front", "front_right", "rear")
MODEL_ROLES = ("obstacle", "search")
MODES = ("nominal", "degraded", "critical")


@dataclass(frozen=True)
class MultiCameraSchedulerConfig:
    """Shared four-camera BPU budget.

    Rates are ordered as front_left/front/front_right/rear.  Obstacle rates never
    fall when the scheduler degrades.  Search is the energy/latency relief
    valve: side search is reduced first and is suppressed at high or unknown
    speed, while front search remains available for approaching litter.
    """

    # 18 obstacle + 6 search jobs/s = 24 jobs/s nominal.  This is a
    # deliberately modest first live-camera profile, not 24 FPS per model.
    obstacle_fps: tuple[float, float, float, float] = (3.0, 8.0, 3.0, 4.0)
    nominal_search_fps: tuple[float, float, float, float] = (1.0, 3.0, 1.0, 1.0)
    degraded_search_fps: tuple[float, float, float, float] = (1.0, 2.0, 1.0, 1.0)
    critical_search_fps: tuple[float, float, float, float] = (0.0, 2.0, 0.0, 0.0)
    maximum_jobs_per_cycle: int = 4
    maximum_input_age_ms: float = 150.0
    cycle_deadline_ms: float = 100.0
    degrade_after_misses: int = 3
    critical_after_misses: int = 6
    recover_after_good_cycles: int = 10
    maximum_side_search_speed_mps: float = 0.60
    maximum_speed_sample_age_ms: float = 150.0
    maximum_supported_speed_mps: float = 5.0
    maximum_obstacle_travel_per_sample_m: float = 0.10
    turn_priority_yaw_rate_rps: float = 0.05

    def validate(self) -> None:
        rate_rows = (
            self.obstacle_fps,
            self.nominal_search_fps,
            self.degraded_search_fps,
            self.critical_search_fps,
        )
        if any(len(row) != len(CAMERA_ROLES) for row in rate_rows):
            raise ValueError("all rate tuples must match the four camera roles")
        if any(
            not math.isfinite(value) or value < 0.0
            for row in rate_rows
            for value in row
        ):
            raise ValueError("camera/model rates must be finite and nonnegative")
        if any(value <= 0.0 for value in self.obstacle_fps):
            raise ValueError("all obstacle camera rates must be positive")
        for nominal, degraded, critical in zip(
            self.nominal_search_fps,
            self.degraded_search_fps,
            self.critical_search_fps,
        ):
            if not nominal >= degraded >= critical:
                raise ValueError("search rates must not increase under overload")
        if not 1 <= self.maximum_jobs_per_cycle <= len(CAMERA_ROLES) * len(MODEL_ROLES):
            raise ValueError("maximum_jobs_per_cycle is invalid")
        positive = (
            self.maximum_input_age_ms,
            self.cycle_deadline_ms,
            self.maximum_side_search_speed_mps,
            self.maximum_speed_sample_age_ms,
            self.maximum_supported_speed_mps,
            self.maximum_obstacle_travel_per_sample_m,
            self.turn_priority_yaw_rate_rps,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("scheduler limits must be finite and positive")
        if self.maximum_side_search_speed_mps > self.maximum_supported_speed_mps:
            raise ValueError("side-search speed cannot exceed supported speed")
        if not 1 <= self.degrade_after_misses < self.critical_after_misses:
            raise ValueError("miss thresholds must satisfy 1 <= degrade < critical")
        if self.recover_after_good_cycles < 1:
            raise ValueError("recover_after_good_cycles must be positive")


@dataclass(frozen=True)
class CameraFrame:
    camera_role: str
    frame_seq: int
    capture_monotonic_ns: int
    payload: Any


@dataclass(frozen=True)
class CameraModelJob:
    camera_role: str
    model_role: str
    frame: CameraFrame
    urgency: float


@dataclass(frozen=True)
class MultiCameraDecision:
    jobs: tuple[CameraModelJob, ...]
    mode: str
    stale_camera_roles: tuple[str, ...]
    side_search_suppressed: bool
    speed_sample_stale: bool
    required_obstacle_fps: float | None
    obstacle_spatial_sampling_met: bool | None
    maximum_front_supported_speed_mps: float
    motion_authorized: bool = False


class MultiCameraComputeScheduler:
    """Arbitrate one BPU budget across front-left/front/front-right/rear streams.

    Each camera owns exactly one latest-frame slot.  A frame may feed both the
    obstacle and litter-search models, but a camera/model pair is never run
    twice for the same sequence.  No output from this class authorizes motion.
    """

    def __init__(self, config: MultiCameraSchedulerConfig | None = None) -> None:
        self.config = config or MultiCameraSchedulerConfig()
        self.config.validate()
        self.mode = "nominal"
        self._pending: dict[str, CameraFrame] = {}
        self._last_submitted_seq = {role: -1 for role in CAMERA_ROLES}
        self._last_submitted_ns = {role: -1 for role in CAMERA_ROLES}
        self._last_dispatch_ns = {
            (camera, model): None
            for camera in CAMERA_ROLES
            for model in MODEL_ROLES
        }
        self._last_dispatched_seq = {
            (camera, model): -1
            for camera in CAMERA_ROLES
            for model in MODEL_ROLES
        }
        self._misses = 0
        self._good_cycles = 0
        self._straight_side_first = "front_left"
        self._last_speed_policy = {
            "vehicle_speed_mps": None,
            "speed_sample_age_ms": None,
            "speed_sample_stale": False,
            "side_search_suppressed": False,
            "required_obstacle_fps": None,
            "obstacle_spatial_sampling_met": None,
            "maximum_front_supported_speed_mps": (
                self.config.obstacle_fps[CAMERA_ROLES.index("front")]
                * self.config.maximum_obstacle_travel_per_sample_m
            ),
        }
        self._statistics: dict[str, Any] = {
            "submitted": {role: 0 for role in CAMERA_ROLES},
            "replaced_pending": {role: 0 for role in CAMERA_ROLES},
            "stale_dropped": {role: 0 for role in CAMERA_ROLES},
            "dispatches": {
                camera: {model: 0 for model in MODEL_ROLES}
                for camera in CAMERA_ROLES
            },
            "cycles": 0,
            "deadline_misses": 0,
            "mode_transitions": 0,
            "side_search_suppressed_cycles": 0,
        }

    def submit(self, frame: CameraFrame) -> None:
        if frame.camera_role not in CAMERA_ROLES:
            raise ValueError("unsupported camera role")
        if (
            not isinstance(frame.frame_seq, int)
            or isinstance(frame.frame_seq, bool)
            or frame.frame_seq <= self._last_submitted_seq[frame.camera_role]
        ):
            raise ValueError("frame sequence must strictly increase per camera")
        if (
            not isinstance(frame.capture_monotonic_ns, int)
            or isinstance(frame.capture_monotonic_ns, bool)
            or frame.capture_monotonic_ns <= self._last_submitted_ns[frame.camera_role]
        ):
            raise ValueError("capture clock must strictly increase per camera")
        if frame.camera_role in self._pending:
            self._statistics["replaced_pending"][frame.camera_role] += 1
        self._pending[frame.camera_role] = frame
        self._last_submitted_seq[frame.camera_role] = frame.frame_seq
        self._last_submitted_ns[frame.camera_role] = frame.capture_monotonic_ns
        self._statistics["submitted"][frame.camera_role] += 1

    def _search_rates(self) -> dict[str, float]:
        row = {
            "nominal": self.config.nominal_search_fps,
            "degraded": self.config.degraded_search_fps,
            "critical": self.config.critical_search_fps,
        }[self.mode]
        return dict(zip(CAMERA_ROLES, row))

    @staticmethod
    def _urgency(last_ns: int | None, now_ns: int, rate: float) -> float:
        if rate <= 0.0:
            return -math.inf
        if last_ns is None:
            return math.inf
        return (now_ns - last_ns) / 1_000_000_000.0 * rate

    def _camera_priority(self, yaw_rate_rps: float, reversing: bool) -> tuple[str, ...]:
        if reversing:
            return ("rear", "front_left", "front_right", "front")
        threshold = self.config.turn_priority_yaw_rate_rps
        if yaw_rate_rps >= threshold:
            return ("front", "front_left", "front_right", "rear")
        if yaw_rate_rps <= -threshold:
            return ("front", "front_right", "front_left", "rear")
        other = "front_right" if self._straight_side_first == "front_left" else "front_left"
        order = ("front", self._straight_side_first, other, "rear")
        self._straight_side_first = other
        return order

    def schedule(
        self,
        now_monotonic_ns: int,
        *,
        vehicle_speed_mps: float | None = None,
        speed_sample_monotonic_ns: int | None = None,
        yaw_rate_rps: float = 0.0,
    ) -> MultiCameraDecision:
        if (
            not isinstance(now_monotonic_ns, int)
            or isinstance(now_monotonic_ns, bool)
            or now_monotonic_ns < 0
        ):
            raise ValueError("scheduler now clock is invalid")
        if (vehicle_speed_mps is None) != (speed_sample_monotonic_ns is None):
            raise ValueError("vehicle speed and sample clock must be supplied together")
        if not isinstance(yaw_rate_rps, (int, float)) or isinstance(yaw_rate_rps, bool):
            raise ValueError("yaw rate must be numeric")
        yaw = float(yaw_rate_rps)
        if not math.isfinite(yaw):
            raise ValueError("yaw rate must be finite")
        speed: float | None = None
        speed_age_ms: float | None = None
        speed_stale = False
        if vehicle_speed_mps is not None:
            if (
                not isinstance(vehicle_speed_mps, (int, float))
                or isinstance(vehicle_speed_mps, bool)
                or not math.isfinite(float(vehicle_speed_mps))
                or abs(float(vehicle_speed_mps)) > self.config.maximum_supported_speed_mps
            ):
                raise ValueError("vehicle speed is invalid or unsupported")
            if (
                not isinstance(speed_sample_monotonic_ns, int)
                or isinstance(speed_sample_monotonic_ns, bool)
                or speed_sample_monotonic_ns < 0
                or speed_sample_monotonic_ns > now_monotonic_ns
            ):
                raise ValueError("speed sample clock is invalid")
            signed_speed = float(vehicle_speed_mps)
            speed = abs(signed_speed)
            speed_age_ms = (
                now_monotonic_ns - speed_sample_monotonic_ns
            ) / 1_000_000.0
            speed_stale = speed_age_ms > self.config.maximum_speed_sample_age_ms

        stale: list[str] = []
        for camera, frame in tuple(self._pending.items()):
            age_ms = (now_monotonic_ns - frame.capture_monotonic_ns) / 1_000_000.0
            if age_ms < 0.0:
                raise ValueError("scheduler now precedes a camera frame")
            if age_ms > self.config.maximum_input_age_ms:
                stale.append(camera)
                del self._pending[camera]
                self._statistics["stale_dropped"][camera] += 1

        side_search_suppressed = bool(
            speed is not None
            and (speed_stale or speed > self.config.maximum_side_search_speed_mps)
        )
        if side_search_suppressed:
            self._statistics["side_search_suppressed_cycles"] += 1
        rate_speed = (
            self.config.maximum_supported_speed_mps
            if speed_stale
            else speed
        )
        required_obstacle_fps = (
            None
            if rate_speed is None
            else max(
                max(self.config.obstacle_fps),
                rate_speed / self.config.maximum_obstacle_travel_per_sample_m,
            )
        )
        maximum_front_supported_speed_mps = (
            self.config.obstacle_fps[CAMERA_ROLES.index("front")]
            * self.config.maximum_obstacle_travel_per_sample_m
        )
        obstacle_spatial_sampling_met = (
            None
            if speed is None
            else (
                not speed_stale
                and speed <= maximum_front_supported_speed_mps + 1e-12
            )
        )
        search_rates = self._search_rates()
        reversing = vehicle_speed_mps is not None and float(vehicle_speed_mps) < 0.0
        camera_order = self._camera_priority(yaw, reversing)
        camera_rank = {camera: index for index, camera in enumerate(camera_order)}
        candidates: list[CameraModelJob] = []
        for camera, frame in self._pending.items():
            for model in MODEL_ROLES:
                key = (camera, model)
                if frame.frame_seq <= self._last_dispatched_seq[key]:
                    continue
                rate = (
                    self.config.obstacle_fps[CAMERA_ROLES.index(camera)]
                    if model == "obstacle"
                    else search_rates[camera]
                )
                if model == "search" and side_search_suppressed and camera != "front":
                    rate = 0.0
                urgency = self._urgency(self._last_dispatch_ns[key], now_monotonic_ns, rate)
                if urgency >= 1.0 or urgency == math.inf:
                    candidates.append(CameraModelJob(camera, model, frame, urgency))

        def sort_key(job: CameraModelJob) -> tuple[int, int, float]:
            return (
                0 if job.model_role == "obstacle" else 1,
                camera_rank[job.camera_role],
                -job.urgency,
            )

        jobs = tuple(sorted(candidates, key=sort_key)[: self.config.maximum_jobs_per_cycle])
        for job in jobs:
            key = (job.camera_role, job.model_role)
            self._last_dispatch_ns[key] = now_monotonic_ns
            self._last_dispatched_seq[key] = job.frame.frame_seq
            self._statistics["dispatches"][job.camera_role][job.model_role] += 1

        # Release a latest-frame slot once both enabled jobs have consumed the
        # sequence.  A deliberately suppressed side-search job may remain only
        # until a newer frame replaces it or the age gate drops it.
        for camera, frame in tuple(self._pending.items()):
            if all(
                self._last_dispatched_seq[(camera, model)] >= frame.frame_seq
                for model in MODEL_ROLES
            ):
                del self._pending[camera]

        self._last_speed_policy = {
            "vehicle_speed_mps": speed,
            "speed_sample_age_ms": speed_age_ms,
            "speed_sample_stale": speed_stale,
            "side_search_suppressed": side_search_suppressed,
            "required_obstacle_fps": required_obstacle_fps,
            "obstacle_spatial_sampling_met": obstacle_spatial_sampling_met,
            "maximum_front_supported_speed_mps": maximum_front_supported_speed_mps,
        }
        return MultiCameraDecision(
            jobs=jobs,
            mode=self.mode,
            stale_camera_roles=tuple(sorted(stale, key=CAMERA_ROLES.index)),
            side_search_suppressed=side_search_suppressed,
            speed_sample_stale=speed_stale,
            required_obstacle_fps=required_obstacle_fps,
            obstacle_spatial_sampling_met=obstacle_spatial_sampling_met,
            maximum_front_supported_speed_mps=maximum_front_supported_speed_mps,
        )

    def observe_cycle(self, elapsed_ms: float, *, success: bool = True) -> str:
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError("cycle elapsed_ms must be finite and nonnegative")
        missed = not success or elapsed_ms > self.config.cycle_deadline_ms
        self._statistics["cycles"] += 1
        if missed:
            self._statistics["deadline_misses"] += 1
            self._misses += 1
            self._good_cycles = 0
            target = (
                "critical"
                if self._misses >= self.config.critical_after_misses
                else "degraded"
                if self._misses >= self.config.degrade_after_misses
                else self.mode
            )
            if MODES.index(target) > MODES.index(self.mode):
                self.mode = target
                self._statistics["mode_transitions"] += 1
        else:
            self._misses = 0
            self._good_cycles += 1
            if self.mode != "nominal" and self._good_cycles >= self.config.recover_after_good_cycles:
                self.mode = MODES[MODES.index(self.mode) - 1]
                self._good_cycles = 0
                self._statistics["mode_transitions"] += 1
        return self.mode

    def report(self) -> dict[str, Any]:
        return {
            "schema": "cleaner.vision-multi-camera-compute-scheduler/1.0",
            "mode": self.mode,
            "camera_roles": list(CAMERA_ROLES),
            "model_roles": list(MODEL_ROLES),
            "latest_frame_slots": sorted(self._pending, key=CAMERA_ROLES.index),
            "maximum_jobs_per_cycle": self.config.maximum_jobs_per_cycle,
            "obstacle_rates_fps": dict(zip(CAMERA_ROLES, self.config.obstacle_fps)),
            "active_search_rates_fps": self._search_rates(),
            "speed_policy": dict(self._last_speed_policy),
            "statistics": {
                "submitted": dict(self._statistics["submitted"]),
                "replaced_pending": dict(self._statistics["replaced_pending"]),
                "stale_dropped": dict(self._statistics["stale_dropped"]),
                "dispatches": {
                    camera: dict(values)
                    for camera, values in self._statistics["dispatches"].items()
                },
                "cycles": self._statistics["cycles"],
                "deadline_misses": self._statistics["deadline_misses"],
                "mode_transitions": self._statistics["mode_transitions"],
                "side_search_suppressed_cycles": self._statistics[
                    "side_search_suppressed_cycles"
                ],
            },
            "target_camera_validated": False,
            "motion_authorized": False,
        }
