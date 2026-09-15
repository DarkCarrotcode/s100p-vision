from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping


SAFETY_ENVELOPE_SCHEMA = "sanitation-spatial-safety-envelope/1"


@dataclass(frozen=True)
class SpatialSafetyEnvelope:
    """Additive, auditable clearance budget used by planning and validation.

    Every error term is a non-negative radial allowance in metres.  Terms are
    added deliberately: this is an engineering envelope, not an assumption that
    independent Gaussian errors cancel.  Dynamic obstacle motion is separate so
    static infrastructure does not receive an unnecessarily large inflation.
    """

    vehicle_radius_m: float = 0.35
    safety_margin_m: float = 0.25
    perception_mapping_error_m: float = 0.0
    vehicle_localization_error_m: float = 0.0
    control_tracking_error_m: float = 0.0
    dynamic_motion_allowance_m: float = 0.0
    provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        names = (
            "vehicle_radius_m",
            "safety_margin_m",
            "perception_mapping_error_m",
            "vehicle_localization_error_m",
            "control_tracking_error_m",
            "dynamic_motion_allowance_m",
        )
        invalid = [
            name for name in names
            if not math.isfinite(float(getattr(self, name))) or float(getattr(self, name)) < 0.0
        ]
        if invalid:
            raise ValueError(f"spatial safety envelope terms must be finite and non-negative: {invalid}")
    @property
    def uncertainty_allowance_m(self) -> float:
        return (
            self.perception_mapping_error_m
            + self.vehicle_localization_error_m
            + self.control_tracking_error_m
        )

    @property
    def static_required_clearance_m(self) -> float:
        return self.vehicle_radius_m + self.safety_margin_m + self.uncertainty_allowance_m

    @property
    def dynamic_required_clearance_m(self) -> float:
        return self.static_required_clearance_m + self.dynamic_motion_allowance_m

    @property
    def qualified_for_target_vehicle(self) -> bool:
        return bool(self.provenance.get("qualified_for_target_vehicle", False))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.update({
            "schema": SAFETY_ENVELOPE_SCHEMA,
            "composition": "additive_conservative",
            "uncertainty_allowance_m": self.uncertainty_allowance_m,
            "static_required_clearance_m": self.static_required_clearance_m,
            "dynamic_required_clearance_m": self.dynamic_required_clearance_m,
        })
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SpatialSafetyEnvelope":
        if payload.get("schema") != SAFETY_ENVELOPE_SCHEMA:
            raise ValueError("unsupported or missing spatial safety envelope schema")
        fields = {
            name: float(payload[name])
            for name in (
                "vehicle_radius_m",
                "safety_margin_m",
                "perception_mapping_error_m",
                "vehicle_localization_error_m",
                "control_tracking_error_m",
                "dynamic_motion_allowance_m",
            )
        }
        envelope = cls(**fields, provenance=dict(payload.get("provenance", {})))
        # Reject stale or hand-edited derived totals instead of silently trusting
        # a human-readable file that no longer matches its component terms.
        for name, expected in (
            ("uncertainty_allowance_m", envelope.uncertainty_allowance_m),
            ("static_required_clearance_m", envelope.static_required_clearance_m),
            ("dynamic_required_clearance_m", envelope.dynamic_required_clearance_m),
        ):
            if name in payload and not math.isclose(float(payload[name]), expected, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"spatial safety envelope derived field is inconsistent: {name}")
        return envelope

    @classmethod
    def load(cls, path: str | Path) -> "SpatialSafetyEnvelope":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def at_least_as_conservative_as(self, required: "SpatialSafetyEnvelope") -> bool:
        """Compare the two safety-relevant totals, independent of attribution."""

        return (
            self.static_required_clearance_m + 1e-9 >= required.static_required_clearance_m
            and self.dynamic_required_clearance_m + 1e-9 >= required.dynamic_required_clearance_m
        )
