from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SPEED_TRACE_SAMPLE_SCHEMA = "cleaner.vision-speed-trace-sample/1.0"
SPEED_TRACE_REPORT_SCHEMA = "cleaner.vision-speed-trace-report/1.0"
SPEED_TRACE_REQUIRED_FIELDS = frozenset({
    "schema",
    "frame_seq",
    "vehicle_speed_mps",
    "sample_age_ms",
})


@dataclass(frozen=True)
class ReplaySpeedSample:
    frame_seq: int
    vehicle_speed_mps: float
    sample_age_ms: float

    def bind_to_capture(self, capture_monotonic_ns: int) -> tuple[float, int]:
        if (
            not isinstance(capture_monotonic_ns, int)
            or isinstance(capture_monotonic_ns, bool)
            or capture_monotonic_ns < 0
        ):
            raise ValueError("capture monotonic clock must be a nonnegative integer")
        age_ns = round(self.sample_age_ms * 1_000_000.0)
        if age_ns > capture_monotonic_ns:
            raise ValueError("speed sample age predates the replay monotonic clock")
        return self.vehicle_speed_mps, capture_monotonic_ns - age_ns


class ReplaySpeedTrace:
    """Strict frame-aligned speed evidence for deterministic offline replay.

    Trace ages are rebound to the replay process monotonic clock.  This avoids
    pretending that a recorded wall clock shares a time domain with the live
    host.  It is a replay adapter, not a ROS 2 odometry or vehicle-bus input.
    """

    def __init__(
        self,
        samples: tuple[ReplaySpeedSample, ...],
        *,
        source_path: str,
        source_sha256: str,
        maximum_supported_speed_mps: float = 5.0,
    ) -> None:
        if (
            not isinstance(maximum_supported_speed_mps, (int, float))
            or isinstance(maximum_supported_speed_mps, bool)
            or not math.isfinite(float(maximum_supported_speed_mps))
            or maximum_supported_speed_mps <= 0.0
        ):
            raise ValueError("maximum supported speed must be positive and finite")
        if not samples:
            raise ValueError("speed trace must contain at least one sample")
        for expected, sample in enumerate(samples):
            if sample.frame_seq != expected:
                raise ValueError("speed trace frame_seq must be contiguous from zero")
            if abs(sample.vehicle_speed_mps) > float(maximum_supported_speed_mps):
                raise ValueError("speed trace contains an unsupported vehicle speed")
        self._samples = samples
        self.source_path = source_path
        self.source_sha256 = source_sha256
        self.maximum_supported_speed_mps = float(maximum_supported_speed_mps)

    def __len__(self) -> int:
        return len(self._samples)

    def bind_frame(
        self,
        frame_seq: int,
        capture_monotonic_ns: int,
    ) -> tuple[float, int]:
        if (
            not isinstance(frame_seq, int)
            or isinstance(frame_seq, bool)
            or frame_seq < 0
            or frame_seq >= len(self._samples)
        ):
            raise ValueError("replay frame has no exactly aligned speed sample")
        sample = self._samples[frame_seq]
        if sample.frame_seq != frame_seq:
            raise RuntimeError("speed trace indexing invariant was violated")
        return sample.bind_to_capture(capture_monotonic_ns)

    def report(self) -> dict[str, Any]:
        speeds = [sample.vehicle_speed_mps for sample in self._samples]
        ages = [sample.sample_age_ms for sample in self._samples]
        return {
            "schema": SPEED_TRACE_REPORT_SCHEMA,
            "sample_schema": SPEED_TRACE_SAMPLE_SCHEMA,
            "mode": "frame_aligned_offline_replay_only",
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "samples": len(self._samples),
            "minimum_vehicle_speed_mps": min(speeds),
            "maximum_vehicle_speed_mps": max(speeds),
            "maximum_sample_age_ms": max(ages),
            "live_odometry_validated": False,
            "motion_authorized": False,
        }


def _parse_sample(payload: Any, *, line_number: int) -> ReplaySpeedSample:
    if not isinstance(payload, dict) or set(payload) != SPEED_TRACE_REQUIRED_FIELDS:
        raise ValueError(
            f"speed trace line {line_number} must contain exactly "
            f"{sorted(SPEED_TRACE_REQUIRED_FIELDS)}"
        )
    if payload["schema"] != SPEED_TRACE_SAMPLE_SCHEMA:
        raise ValueError(f"speed trace line {line_number} has an unsupported schema")
    frame_seq = payload["frame_seq"]
    speed = payload["vehicle_speed_mps"]
    age_ms = payload["sample_age_ms"]
    if not isinstance(frame_seq, int) or isinstance(frame_seq, bool) or frame_seq < 0:
        raise ValueError(f"speed trace line {line_number} has an invalid frame_seq")
    if (
        not isinstance(speed, (int, float))
        or isinstance(speed, bool)
        or not math.isfinite(float(speed))
    ):
        raise ValueError(f"speed trace line {line_number} has an invalid vehicle speed")
    if (
        not isinstance(age_ms, (int, float))
        or isinstance(age_ms, bool)
        or not math.isfinite(float(age_ms))
        or age_ms < 0.0
    ):
        raise ValueError(f"speed trace line {line_number} has an invalid sample age")
    return ReplaySpeedSample(frame_seq, float(speed), float(age_ms))


def _reject_duplicate_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"speed trace contains duplicate JSON field: {key}")
        payload[key] = value
    return payload


def load_replay_speed_trace(
    path: str | Path,
    *,
    maximum_supported_speed_mps: float = 5.0,
) -> ReplaySpeedTrace:
    source = Path(path).resolve()
    raw = source.read_bytes()
    samples: list[ReplaySpeedSample] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"speed trace line {line_number} is blank")
        try:
            payload = json.loads(line, object_pairs_hook=_reject_duplicate_fields)
        except json.JSONDecodeError as exc:
            raise ValueError(f"speed trace line {line_number} is not valid JSON") from exc
        samples.append(_parse_sample(payload, line_number=line_number))
    return ReplaySpeedTrace(
        tuple(samples),
        source_path=str(source),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        maximum_supported_speed_mps=maximum_supported_speed_mps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a frame-aligned offline vehicle-speed JSONL trace"
    )
    parser.add_argument("trace")
    parser.add_argument("--maximum-supported-speed-mps", type=float, default=5.0)
    args = parser.parse_args()
    trace = load_replay_speed_trace(
        args.trace,
        maximum_supported_speed_mps=args.maximum_supported_speed_mps,
    )
    print(json.dumps(trace.report(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
