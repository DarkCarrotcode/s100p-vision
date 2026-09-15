from __future__ import annotations

import math
from typing import Any, Mapping

from .hbn_frame_ipc import CAMERA_ROLES, HbnNv12Frame


ORDERED_ROLES = ("front_left", "front", "front_right")


class HbnFrameTripletAssembler:
    """Latest-only timestamp gate for three-camera map-fusion inputs.

    Independent obstacle inference does not need to pass this gate. Anything
    that fuses observations from multiple cameras into one map update does.
    """

    def __init__(
        self,
        channel_by_role: Mapping[str, str],
        *,
        maximum_skew_ms: float,
        require_hardware_synchronization: bool = False,
    ) -> None:
        if set(channel_by_role) != set(ORDERED_ROLES):
            raise ValueError("channel mapping must define exactly three camera roles")
        channels = tuple(channel_by_role[role] for role in ORDERED_ROLES)
        if any(not isinstance(item, str) or not item for item in channels):
            raise ValueError("channel identifiers must be non-empty strings")
        if len(set(channels)) != 3:
            raise ValueError("each role must bind a unique physical channel")
        if (
            isinstance(maximum_skew_ms, bool)
            or not isinstance(maximum_skew_ms, (int, float))
            or not math.isfinite(maximum_skew_ms)
            or not 0.0 < maximum_skew_ms <= 20.0
        ):
            raise ValueError("maximum_skew_ms must be finite and in (0, 20]")
        if not isinstance(require_hardware_synchronization, bool):
            raise ValueError("hardware synchronization policy must be boolean")
        self.channel_by_role = dict(channel_by_role)
        self.maximum_skew_ns = int(float(maximum_skew_ms) * 1_000_000)
        self.require_hardware_synchronization = require_hardware_synchronization
        self._pending: dict[str, HbnNv12Frame] = {}
        self._last_sequence = dict.fromkeys(ORDERED_ROLES, -1)
        self._last_timestamp = dict.fromkeys(ORDERED_ROLES, -1)
        self._received = dict.fromkeys(ORDERED_ROLES, 0)
        self._replaced = dict.fromkeys(ORDERED_ROLES, 0)
        self._skew_dropped = dict.fromkeys(ORDERED_ROLES, 0)
        self._source_reset_dropped = dict.fromkeys(ORDERED_ROLES, 0)
        self._emitted_triplets = 0
        self._maximum_observed_skew_ns = 0

    def ingest(
        self, frames: list[HbnNv12Frame]
    ) -> tuple[tuple[HbnNv12Frame, HbnNv12Frame, HbnNv12Frame], ...]:
        if not isinstance(frames, list):
            raise TypeError("frames must be a list")
        next_sequences = dict(self._last_sequence)
        next_timestamps = dict(self._last_timestamp)
        for frame in frames:
            if not isinstance(frame, HbnNv12Frame):
                raise TypeError("pairing ingress accepts only HbnNv12Frame values")
            header = frame.header
            if self.channel_by_role[header.role] != header.channel_id:
                raise ValueError("frame channel does not match its physical role binding")
            if header.timestamp_source != "vin_hardware":
                raise ValueError("map pairing requires VIN hardware timestamps")
            if self.require_hardware_synchronization and not header.hardware_synchronized:
                raise ValueError("map pairing requires hardware-synchronized frames")
            if header.sequence <= next_sequences[header.role]:
                raise ValueError("frame sequence must increase strictly per role")
            if header.capture_monotonic_ns <= next_timestamps[header.role]:
                raise ValueError("frame timestamp must increase strictly per role")
            next_sequences[header.role] = header.sequence
            next_timestamps[header.role] = header.capture_monotonic_ns

        emitted: list[tuple[HbnNv12Frame, HbnNv12Frame, HbnNv12Frame]] = []
        for frame in frames:
            role = frame.header.role
            if role in self._pending:
                self._replaced[role] += 1
            self._pending[role] = frame
            self._received[role] += 1
            if set(self._pending) != set(ORDERED_ROLES):
                continue
            timestamps = {
                name: item.header.capture_monotonic_ns
                for name, item in self._pending.items()
            }
            earliest = min(timestamps.values())
            latest = max(timestamps.values())
            skew = latest - earliest
            self._maximum_observed_skew_ns = max(self._maximum_observed_skew_ns, skew)
            if skew > self.maximum_skew_ns:
                for name, timestamp in tuple(timestamps.items()):
                    if timestamp == earliest:
                        del self._pending[name]
                        self._skew_dropped[name] += 1
                continue
            triplet = tuple(self._pending[name] for name in ORDERED_ROLES)
            emitted.append(triplet)  # type: ignore[arg-type]
            self._pending.clear()
            self._emitted_triplets += 1
        self._last_sequence = next_sequences
        self._last_timestamp = next_timestamps
        return tuple(emitted)

    def discard_pending_on_source_reset(self) -> None:
        """Prevent a partial pre-disconnect group from crossing a reconnect."""
        for role in tuple(self._pending):
            self._source_reset_dropped[role] += 1
        self._pending.clear()

    def report(self) -> dict[str, Any]:
        return {
            "schema": "cleaner.hbn-frame-triplet-assembler/1.0",
            "channel_by_role": dict(self.channel_by_role),
            "timestamp_source": "vin_hardware",
            "maximum_skew_ms": self.maximum_skew_ns / 1_000_000.0,
            "require_hardware_synchronization": self.require_hardware_synchronization,
            "received": dict(self._received),
            "replaced_pending": dict(self._replaced),
            "skew_dropped": dict(self._skew_dropped),
            "source_reset_dropped": dict(self._source_reset_dropped),
            "pending_roles": sorted(self._pending),
            "emitted_triplets": self._emitted_triplets,
            "maximum_observed_skew_ms": self._maximum_observed_skew_ns / 1_000_000.0,
            "map_fusion_input_qualified": self._emitted_triplets > 0,
            "motion_authorized": False,
        }
