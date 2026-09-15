from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .hbn_frame_ipc import CAMERA_ROLES, HbnNv12Frame, nv12_to_bgr
from .multi_camera_scheduler import CAMERA_ROLES as SCHEDULER_CAMERA_ROLES
from .multi_camera_scheduler import (
    CameraFrame,
    MultiCameraComputeScheduler,
    MultiCameraDecision,
)


class LazyBgrFrame:
    """Keep NV12 compressed in memory layout until a selected job needs BGR."""

    def __init__(self, frame: HbnNv12Frame) -> None:
        self.frame = frame
        self._bgr: Any | None = None
        self.materializations = 0

    def materialize(self) -> Any:
        if self._bgr is None:
            self._bgr = nv12_to_bgr(self.frame.header, self.frame.payload)
            self.materializations += 1
        return self._bgr


@dataclass(frozen=True)
class MaterializedCameraJob:
    camera_role: str
    model_role: str
    channel_id: str
    frame_seq: int
    capture_monotonic_ns: int
    image_bgr: Any
    urgency: float
    motion_authorized: bool = False


class HbnSchedulerBridge:
    """Bind native HBN frames to the existing latest-frame compute scheduler."""

    def __init__(
        self,
        scheduler: MultiCameraComputeScheduler,
        channel_by_role: Mapping[str, str],
        *,
        require_hardware_synchronization: bool = False,
    ) -> None:
        roles = tuple(role for role in SCHEDULER_CAMERA_ROLES if role in channel_by_role)
        if frozenset(roles) not in {
            frozenset({"front_left", "front", "front_right"}),
            frozenset(CAMERA_ROLES),
        }:
            raise ValueError("channel mapping must define the three front roles or all four roles")
        channels = tuple(channel_by_role[role] for role in roles)
        if any(not isinstance(value, str) or not value for value in channels):
            raise ValueError("channel identifiers must be non-empty strings")
        if len(set(channels)) != len(channels):
            raise ValueError("each camera role must bind a unique channel")
        if not isinstance(require_hardware_synchronization, bool):
            raise ValueError("hardware synchronization policy must be boolean")
        self.scheduler = scheduler
        self.channel_by_role = dict(channel_by_role)
        self.camera_roles = roles
        self.require_hardware_synchronization = require_hardware_synchronization
        self._last_sequence = {role: -1 for role in roles}
        self._last_timestamp = {role: -1 for role in roles}
        self._received = {role: 0 for role in roles}
        self._materialized = {role: 0 for role in roles}

    def ingest(self, frames: list[HbnNv12Frame]) -> None:
        if not isinstance(frames, list):
            raise TypeError("frames must be a list")
        next_sequences = dict(self._last_sequence)
        next_timestamps = dict(self._last_timestamp)
        for frame in frames:
            if not isinstance(frame, HbnNv12Frame):
                raise TypeError("ingress accepts only HbnNv12Frame values")
            header = frame.header
            if header.role not in self.channel_by_role:
                raise ValueError("HBN role is not configured on this bridge")
            if self.channel_by_role[header.role] != header.channel_id:
                raise ValueError("HBN channel does not match its physically bound camera role")
            if self.require_hardware_synchronization and not header.hardware_synchronized:
                raise ValueError("hardware-synchronized frame is required by this bridge")
            if header.sequence <= next_sequences[header.role]:
                raise ValueError("HBN sequence must increase strictly per role")
            if header.capture_monotonic_ns <= next_timestamps[header.role]:
                raise ValueError("HBN timestamp must increase strictly per role")
            next_sequences[header.role] = header.sequence
            next_timestamps[header.role] = header.capture_monotonic_ns

        # Validation above is batch-wide, so a bad later frame cannot partially
        # submit earlier frames from the same socket read.
        for frame in frames:
            header = frame.header
            self.scheduler.submit(CameraFrame(
                camera_role=header.role,
                frame_seq=header.sequence,
                capture_monotonic_ns=header.capture_monotonic_ns,
                payload=LazyBgrFrame(frame),
            ))
            self._received[header.role] += 1
        self._last_sequence = next_sequences
        self._last_timestamp = next_timestamps

    def schedule(
        self,
        now_monotonic_ns: int,
        *,
        vehicle_speed_mps: float | None = None,
        speed_sample_monotonic_ns: int | None = None,
        yaw_rate_rps: float = 0.0,
    ) -> tuple[MultiCameraDecision, tuple[MaterializedCameraJob, ...]]:
        decision = self.scheduler.schedule(
            now_monotonic_ns,
            vehicle_speed_mps=vehicle_speed_mps,
            speed_sample_monotonic_ns=speed_sample_monotonic_ns,
            yaw_rate_rps=yaw_rate_rps,
        )
        jobs: list[MaterializedCameraJob] = []
        seen_materializations: set[int] = set()
        for job in decision.jobs:
            lazy = job.frame.payload
            if not isinstance(lazy, LazyBgrFrame):
                raise RuntimeError("scheduler returned a non-HBN payload")
            before = lazy.materializations
            image = lazy.materialize()
            if lazy.materializations > before and id(lazy) not in seen_materializations:
                self._materialized[job.camera_role] += 1
                seen_materializations.add(id(lazy))
            jobs.append(MaterializedCameraJob(
                camera_role=job.camera_role,
                model_role=job.model_role,
                channel_id=lazy.frame.header.channel_id,
                frame_seq=job.frame.frame_seq,
                capture_monotonic_ns=job.frame.capture_monotonic_ns,
                image_bgr=image,
                urgency=job.urgency,
            ))
        return decision, tuple(jobs)

    def report(self) -> dict[str, Any]:
        return {
            "schema": "cleaner.vision-hbn-scheduler-bridge/1.0",
            "channel_by_role": dict(self.channel_by_role),
            "require_hardware_synchronization": self.require_hardware_synchronization,
            "received": dict(self._received),
            "bgr_materializations": dict(self._materialized),
            "scheduler": self.scheduler.report(),
            "live_camera_validated": False,
            "map_write_allowed": False,
            "motion_authorized": False,
        }
