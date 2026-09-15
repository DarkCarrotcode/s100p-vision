from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math


STATUS_PROTOCOL = "cleaner.vision-status/1.0"


@dataclass(frozen=True)
class VisionStatus:
    ready: bool
    camera_ready: bool
    model_ready: bool
    model: str
    input_fps: float
    inference_fps: float
    dropped_frames: int
    last_frame_age_ms: float | None
    error: str | None
    capture_monotonic_ns: int
    protocol: str = STATUS_PROTOCOL

    def validate(self) -> None:
        if self.protocol != STATUS_PROTOCOL:
            raise ValueError("unsupported vision status protocol")
        if not self.model.strip():
            raise ValueError("status model must be non-empty")
        if not all(math.isfinite(value) and value >= 0.0 for value in (self.input_fps, self.inference_fps)):
            raise ValueError("status FPS values must be finite and nonnegative")
        if isinstance(self.dropped_frames, bool) or self.dropped_frames < 0:
            raise ValueError("dropped_frames must be nonnegative")
        if self.last_frame_age_ms is not None and (
            not math.isfinite(self.last_frame_age_ms) or self.last_frame_age_ms < 0.0
        ):
            raise ValueError("last_frame_age_ms must be nonnegative when present")
        if self.capture_monotonic_ns < 0:
            raise ValueError("capture_monotonic_ns must be nonnegative")
        if self.ready != (self.camera_ready and self.model_ready and self.error is None):
            raise ValueError("ready must exactly reflect camera/model/error state")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

