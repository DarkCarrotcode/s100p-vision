from __future__ import annotations

import math

from .targets import GarbageTarget


def build_clean_point_preview_request(
    target: GarbageTarget,
    *,
    now_monotonic_ns: int,
    minimum_score: float,
    maximum_position_std_m: float,
    maximum_age_ms: float,
) -> dict:
    """Build a fail-closed cleaner-ai request that can only be a preview.

    This function does not send HTTP, import cleaner-ai, or expose an execute
    argument. A caller therefore cannot accidentally turn the vision fact into
    motion by toggling a boolean at this boundary.
    """
    target.validate()
    limits = (minimum_score, maximum_position_std_m, maximum_age_ms)
    if not all(math.isfinite(value) and value >= 0.0 for value in limits):
        raise ValueError("preview thresholds must be finite and nonnegative")
    if (
        not isinstance(now_monotonic_ns, int)
        or isinstance(now_monotonic_ns, bool)
        or now_monotonic_ns < target.localization.last_seen_monotonic_ns
    ):
        raise ValueError("preview clock precedes target observation")
    if target.status != "selected":
        raise ValueError("only an explicitly selected target can be previewed")
    if target.pose.frame != "map":
        raise ValueError("clean_point preview requires a synchronized map pose")
    if target.score < minimum_score:
        raise ValueError("target score is below the preview threshold")
    if target.localization.position_std_m > maximum_position_std_m:
        raise ValueError("target localization uncertainty exceeds the preview limit")
    age_ms = (
        now_monotonic_ns - target.localization.last_seen_monotonic_ns
    ) / 1_000_000.0
    if age_ms > maximum_age_ms:
        raise ValueError("target observation is stale")
    return {
        "request_id": f"vision-target-{target.target_id}",
        "execute": False,
        "confirmed": False,
        "plan": {
            "intent": "execute_plan",
            "actions": [{
                "action": "clean_point",
                "parameters": {
                    "x_m": float(target.pose.x_m),
                    "y_m": float(target.pose.y_m),
                    "frame": "map",
                },
            }],
            "requires_confirmation": True,
            "reply": f"预览清扫视觉目标 {target.target_id}",
        },
    }

