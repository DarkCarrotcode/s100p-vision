from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any


TARGET_PROTOCOL = "cleaner.garbage-target/1.0"
TARGET_STATES = {
    "candidate", "selected", "assigned", "approaching",
    "cleaned", "unreachable", "lost",
}
_TARGET_ID = re.compile(r"^track-[0-9]{6,}$")


@dataclass(frozen=True)
class TargetPose:
    frame: str
    x_m: float
    y_m: float
    z_m: float = 0.0

    def validate(self) -> None:
        if self.frame not in {"base_link", "odom", "map"}:
            raise ValueError("target pose frame must be base_link, odom or map")
        if not all(math.isfinite(value) for value in (self.x_m, self.y_m, self.z_m)):
            raise ValueError("target pose coordinates must be finite")


@dataclass(frozen=True)
class LocalizationEvidence:
    method: str
    position_std_m: float
    last_seen_monotonic_ns: int

    def validate(self) -> None:
        if not self.method.strip() or self.method == "not_localized":
            raise ValueError("target localization method must identify real localization evidence")
        if not math.isfinite(self.position_std_m) or self.position_std_m < 0.0:
            raise ValueError("position_std_m must be finite and nonnegative")
        if (
            not isinstance(self.last_seen_monotonic_ns, int)
            or isinstance(self.last_seen_monotonic_ns, bool)
            or self.last_seen_monotonic_ns < 0
        ):
            raise ValueError("last_seen_monotonic_ns must be a nonnegative integer")


@dataclass(frozen=True)
class GarbageTarget:
    target_id: str
    class_name: str
    score: float
    pose: TargetPose
    localization: LocalizationEvidence
    status: str = "candidate"
    protocol: str = TARGET_PROTOCOL

    def validate(self) -> None:
        if self.protocol != TARGET_PROTOCOL:
            raise ValueError("unsupported garbage-target protocol")
        if not _TARGET_ID.fullmatch(self.target_id):
            raise ValueError("target_id must be a stable track ID")
        if not self.class_name.strip():
            raise ValueError("target class_name must be non-empty")
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("target score must be in [0, 1]")
        if self.status not in TARGET_STATES:
            raise ValueError("unsupported target status")
        self.pose.validate()
        self.localization.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "protocol": self.protocol,
            "target_id": self.target_id,
            "class_name": self.class_name,
            "score": float(self.score),
            "pose": asdict(self.pose),
            "localization": asdict(self.localization),
            "status": self.status,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

