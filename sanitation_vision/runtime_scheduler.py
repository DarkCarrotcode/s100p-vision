from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


MODELS = ("obstacle", "search", "near")
MODES = ("nominal", "degraded", "critical")


@dataclass(frozen=True)
class RuntimeSchedulerConfig:
    obstacle_fps: float = 15.0
    search_fps: float = 15.0
    near_fps: float = 5.0
    degraded_search_fps: float = 10.0
    degraded_near_fps: float = 2.5
    critical_search_fps: float = 5.0
    maximum_input_age_s: float = 0.15
    maximum_publish_age_s: float = 0.20
    maximum_camera_age_s: float = 0.25
    maximum_obstacle_age_s: float = 0.25
    maximum_pose_alignment_age_s: float = 0.15
    maximum_ground_plane_alignment_age_s: float = 0.15
    require_ground_plane_alignment: bool = False
    cycle_deadline_s: float = 0.10
    degrade_after_misses: int = 3
    critical_after_misses: int = 6
    recover_after_good_cycles: int = 10

    def validate(self) -> None:
        rates = (
            self.obstacle_fps,
            self.search_fps,
            self.near_fps,
            self.degraded_search_fps,
            self.degraded_near_fps,
            self.critical_search_fps,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in rates):
            raise ValueError("all runtime model rates must be positive and finite")
        ages = (
            self.maximum_input_age_s,
            self.maximum_publish_age_s,
            self.maximum_camera_age_s,
            self.maximum_obstacle_age_s,
            self.maximum_pose_alignment_age_s,
            self.maximum_ground_plane_alignment_age_s,
            self.cycle_deadline_s,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in ages):
            raise ValueError("all runtime age/deadline limits must be positive and finite")
        if self.maximum_input_age_s > self.maximum_camera_age_s:
            raise ValueError("maximum_input_age_s cannot exceed maximum_camera_age_s")
        if self.maximum_publish_age_s > self.maximum_obstacle_age_s:
            raise ValueError("maximum_publish_age_s cannot exceed maximum_obstacle_age_s")
        if not 1 <= self.degrade_after_misses < self.critical_after_misses:
            raise ValueError("miss thresholds must satisfy 1 <= degrade < critical")
        if self.recover_after_good_cycles < 1:
            raise ValueError("recover_after_good_cycles must be positive")


@dataclass(frozen=True)
class CapturedFrame:
    frame_id: int
    capture_timestamp_s: float
    payload: Any = None


@dataclass(frozen=True)
class ScheduleDecision:
    frame: CapturedFrame | None
    models: tuple[str, ...]
    scheduler_mode: str
    motion_authorized: bool
    safety_reasons: tuple[str, ...]
    frame_age_s: float | None
    discarded_stale_input: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_id": None if self.frame is None else self.frame.frame_id,
            "capture_timestamp_s": None if self.frame is None else self.frame.capture_timestamp_s,
            "models": list(self.models),
            "scheduler_mode": self.scheduler_mode,
            "motion_authorized": self.motion_authorized,
            "safety_reasons": list(self.safety_reasons),
            "frame_age_ms": None if self.frame_age_s is None else self.frame_age_s * 1000.0,
            "discarded_stale_input": self.discarded_stale_input,
        }


class LatestFrameScheduler:
    """Deterministic core for a queue-length-one vehicle perception runtime.

    Camera callbacks call :meth:`submit`; the worker calls :meth:`schedule_latest`.
    A new capture atomically replaces an unprocessed one, so compute overload can
    reduce effective FPS but cannot turn into an ever-growing queue of old images.
    Obstacle inference keeps its configured rate in all modes. Repeated whole-cycle
    deadline misses first reduce leaf refinement, then reduce litter SEARCH while
    disabling leaf refinement. Fresh camera and obstacle evidence remain mandatory
    before motion is authorized.
    """

    def __init__(self, config: RuntimeSchedulerConfig | None = None):
        self.config = config or RuntimeSchedulerConfig()
        self.config.validate()
        self.mode = "nominal"
        self._pending: CapturedFrame | None = None
        self._last_capture_s: float | None = None
        self._last_frame_id: int | None = None
        self._last_dispatch_s = {name: -math.inf for name in MODELS}
        self._last_result_capture_s = {name: -math.inf for name in MODELS}
        self._last_obstacle_capture_s: float | None = None
        self._last_pose_alignment_s: float | None = None
        self._last_ground_plane_alignment_s: float | None = None
        self._consecutive_misses = 0
        self._consecutive_good = 0
        self._stats = {
            "captured": 0,
            "replaced_oldest": 0,
            "stale_input_discarded": 0,
            "rate_limited_frames": 0,
            "cycles": 0,
            "deadline_misses": 0,
            "results_accepted": 0,
            "results_rejected": 0,
            "obstacle_failures": 0,
            "pose_alignments": 0,
            "ground_plane_alignments": 0,
            "mode_transitions": 0,
        }

    @staticmethod
    def _finite_timestamp(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result) or result < 0.0:
            raise ValueError(f"{name} must be nonnegative and finite")
        return result

    @property
    def queue_depth(self) -> int:
        return int(self._pending is not None)

    def submit(self, frame: CapturedFrame) -> None:
        timestamp = self._finite_timestamp(frame.capture_timestamp_s, "capture timestamp")
        if self._last_capture_s is not None and timestamp <= self._last_capture_s:
            raise ValueError("capture timestamps must be strictly increasing")
        if self._last_frame_id is not None and frame.frame_id <= self._last_frame_id:
            raise ValueError("frame_id values must be strictly increasing")
        if self._pending is not None:
            self._stats["replaced_oldest"] += 1
        self._pending = frame
        self._last_capture_s = timestamp
        self._last_frame_id = frame.frame_id
        self._stats["captured"] += 1

    def _rates(self) -> dict[str, float]:
        if self.mode == "nominal":
            return {
                "obstacle": self.config.obstacle_fps,
                "search": self.config.search_fps,
                "near": self.config.near_fps,
            }
        if self.mode == "degraded":
            return {
                "obstacle": self.config.obstacle_fps,
                "search": self.config.degraded_search_fps,
                "near": self.config.degraded_near_fps,
            }
        return {
            "obstacle": self.config.obstacle_fps,
            "search": self.config.critical_search_fps,
            "near": 0.0,
        }

    def _due(self, model: str, now_s: float, rate: float) -> bool:
        return rate > 0.0 and now_s - self._last_dispatch_s[model] >= 1.0 / rate - 1e-12

    def safety_state(self, now_s: float) -> tuple[bool, tuple[str, ...]]:
        now = self._finite_timestamp(now_s, "now_s")
        reasons: list[str] = []
        if self._last_capture_s is None:
            reasons.append("camera_missing")
        elif now < self._last_capture_s:
            raise ValueError("now_s precedes the latest camera timestamp")
        elif now - self._last_capture_s > self.config.maximum_camera_age_s:
            reasons.append("camera_stale")
        if self._last_obstacle_capture_s is None:
            reasons.append("obstacle_result_missing")
        elif now < self._last_obstacle_capture_s:
            raise ValueError("now_s precedes the latest obstacle capture timestamp")
        elif now - self._last_obstacle_capture_s > self.config.maximum_obstacle_age_s:
            reasons.append("obstacle_result_stale")
        if self._last_pose_alignment_s is None:
            reasons.append("pose_alignment_missing")
        elif now < self._last_pose_alignment_s:
            raise ValueError("now_s precedes the latest pose alignment timestamp")
        elif now - self._last_pose_alignment_s > self.config.maximum_pose_alignment_age_s:
            reasons.append("pose_alignment_stale")
        if self.config.require_ground_plane_alignment:
            if self._last_ground_plane_alignment_s is None:
                reasons.append("ground_plane_alignment_missing")
            elif now < self._last_ground_plane_alignment_s:
                raise ValueError("now_s precedes the latest ground-plane alignment timestamp")
            elif now - self._last_ground_plane_alignment_s > self.config.maximum_ground_plane_alignment_age_s:
                reasons.append("ground_plane_alignment_stale")
        return not reasons, tuple(reasons)

    def record_pose_alignment(self, camera_timestamp_s: float) -> None:
        timestamp = self._finite_timestamp(camera_timestamp_s, "pose alignment timestamp")
        if self._last_capture_s is None:
            raise ValueError("cannot record pose alignment before a camera frame")
        if timestamp > self._last_capture_s + 1e-12:
            raise ValueError("pose alignment timestamp is newer than the latest camera frame")
        if self._last_pose_alignment_s is not None and timestamp <= self._last_pose_alignment_s:
            raise ValueError("pose alignment timestamps must be strictly increasing")
        self._last_pose_alignment_s = timestamp
        self._stats["pose_alignments"] += 1

    def record_ground_plane_alignment(self, camera_timestamp_s: float) -> None:
        timestamp = self._finite_timestamp(camera_timestamp_s, "ground-plane alignment timestamp")
        if self._last_capture_s is None:
            raise ValueError("cannot record ground-plane alignment before a camera frame")
        if timestamp > self._last_capture_s + 1e-12:
            raise ValueError("ground-plane alignment timestamp is newer than the latest camera frame")
        if self._last_ground_plane_alignment_s is not None and timestamp <= self._last_ground_plane_alignment_s:
            raise ValueError("ground-plane alignment timestamps must be strictly increasing")
        self._last_ground_plane_alignment_s = timestamp
        self._stats["ground_plane_alignments"] += 1

    def schedule_latest(self, now_s: float, *, near_candidate: bool = False) -> ScheduleDecision:
        now = self._finite_timestamp(now_s, "now_s")
        frame = self._pending
        self._pending = None
        stale = False
        frame_age: float | None = None
        models: list[str] = []
        if frame is not None:
            frame_age = now - frame.capture_timestamp_s
            if frame_age < 0.0:
                raise ValueError("now_s precedes the pending frame timestamp")
            if frame_age > self.config.maximum_input_age_s:
                stale = True
                self._stats["stale_input_discarded"] += 1
                frame = None
            else:
                rates = self._rates()
                for model in MODELS:  # Safety-critical obstacle work is always first.
                    if model == "near" and not near_candidate:
                        continue
                    if self._due(model, now, rates[model]):
                        models.append(model)
                        self._last_dispatch_s[model] = now
                if not models:
                    self._stats["rate_limited_frames"] += 1
        authorized, reasons = self.safety_state(now)
        return ScheduleDecision(
            frame=frame,
            models=tuple(models),
            scheduler_mode=self.mode,
            motion_authorized=authorized,
            safety_reasons=reasons,
            frame_age_s=frame_age,
            discarded_stale_input=stale,
        )

    def record_result(
        self,
        model: str,
        *,
        capture_timestamp_s: float,
        completion_timestamp_s: float,
        success: bool = True,
    ) -> bool:
        if model not in MODELS:
            raise ValueError(f"unknown runtime model: {model}")
        capture = self._finite_timestamp(capture_timestamp_s, "capture timestamp")
        completion = self._finite_timestamp(completion_timestamp_s, "completion timestamp")
        if completion < capture:
            raise ValueError("completion timestamp precedes capture timestamp")
        accepted = (
            bool(success)
            and completion - capture <= self.config.maximum_publish_age_s
            and capture > self._last_result_capture_s[model]
        )
        if accepted:
            self._stats["results_accepted"] += 1
            self._last_result_capture_s[model] = capture
            if model == "obstacle":
                self._last_obstacle_capture_s = capture
        else:
            self._stats["results_rejected"] += 1
            if model == "obstacle":
                self._stats["obstacle_failures"] += 1
        return accepted

    def observe_cycle(self, end_to_end_s: float, *, success: bool = True) -> str:
        latency = float(end_to_end_s)
        if not math.isfinite(latency) or latency < 0.0:
            raise ValueError("cycle latency must be nonnegative and finite")
        missed = not success or latency > self.config.cycle_deadline_s
        self._stats["cycles"] += 1
        if missed:
            self._stats["deadline_misses"] += 1
            self._consecutive_misses += 1
            self._consecutive_good = 0
            target = (
                "critical"
                if self._consecutive_misses >= self.config.critical_after_misses
                else "degraded"
                if self._consecutive_misses >= self.config.degrade_after_misses
                else self.mode
            )
            if MODES.index(target) > MODES.index(self.mode):
                self.mode = target
                self._stats["mode_transitions"] += 1
        else:
            self._consecutive_misses = 0
            self._consecutive_good += 1
            if self.mode != "nominal" and self._consecutive_good >= self.config.recover_after_good_cycles:
                self.mode = MODES[MODES.index(self.mode) - 1]
                self._consecutive_good = 0
                self._stats["mode_transitions"] += 1
        return self.mode

    def report(self, now_s: float) -> dict[str, Any]:
        authorized, reasons = self.safety_state(now_s)
        return {
            "schema": "sanitation-runtime-scheduler/2",
            "mode": self.mode,
            "queue_depth": self.queue_depth,
            "active_rates_fps": self._rates(),
            "motion_authorized": authorized,
            "safety_reasons": list(reasons),
            "last_capture_timestamp_s": self._last_capture_s,
            "last_obstacle_capture_timestamp_s": self._last_obstacle_capture_s,
            "last_pose_alignment_timestamp_s": self._last_pose_alignment_s,
            "last_ground_plane_alignment_timestamp_s": self._last_ground_plane_alignment_s,
            "ground_plane_age_ms": (
                None
                if self._last_ground_plane_alignment_s is None
                else (float(now_s) - self._last_ground_plane_alignment_s) * 1000.0
            ),
            "last_accepted_result_capture_s": {
                name: None if not math.isfinite(value) else value
                for name, value in self._last_result_capture_s.items()
            },
            "consecutive_deadline_misses": self._consecutive_misses,
            "consecutive_good_cycles": self._consecutive_good,
            "statistics": dict(self._stats),
        }
