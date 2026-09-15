from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Iterable

from .protocol import Detection, FrameDetections


FUSION_SCHEMA = "cleaner.vision-candidate-fusion/1.0"
_TRACK_ID = re.compile(r"^track-[0-9]{6,}$")


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class SurfaceContactEvidence:
    """Surface-model result sampled around one tracked bbox contact pixel."""

    target_id: str
    source: str
    frame_seq: int
    capture_monotonic_ns: int
    model_sha256: str
    traversable_probability: float
    valid_contact_fraction: float

    def validate(self) -> None:
        if not _TRACK_ID.fullmatch(self.target_id):
            raise ValueError("surface evidence target_id is invalid")
        if not self.source.strip():
            raise ValueError("surface evidence source is empty")
        if (
            not isinstance(self.frame_seq, int)
            or isinstance(self.frame_seq, bool)
            or self.frame_seq < 0
            or not isinstance(self.capture_monotonic_ns, int)
            or isinstance(self.capture_monotonic_ns, bool)
            or self.capture_monotonic_ns < 0
        ):
            raise ValueError("surface evidence clocks are invalid")
        if not re.fullmatch(r"[0-9a-f]{64}", self.model_sha256):
            raise ValueError("surface evidence requires a lowercase model SHA-256")
        if not all(
            math.isfinite(value) and 0.0 <= value <= 1.0
            for value in (self.traversable_probability, self.valid_contact_fraction)
        ):
            raise ValueError("surface probabilities must be finite and in [0, 1]")


def _validate_same_image(primary: FrameDetections, auxiliary: FrameDetections) -> None:
    if (
        auxiliary.source != primary.source
        or auxiliary.frame_id != primary.frame_id
        or auxiliary.frame_seq != primary.frame_seq
        or auxiliary.capture_monotonic_ns != primary.capture_monotonic_ns
        or auxiliary.image != primary.image
    ):
        raise ValueError(
            "bbox fusion requires the exact same source frame and capture timestamp; "
            "cross-frame bbox matching needs explicit ego-motion compensation"
        )


def fuse_candidate_evidence(
    search: FrameDetections,
    *,
    now_monotonic_ns: int,
    search_classes: Iterable[str] = ("litter",),
    refine: FrameDetections | None = None,
    surface: Iterable[SurfaceContactEvidence] = (),
    maximum_age_ms: float = 250.0,
    minimum_refine_iou: float = 0.35,
    minimum_traversable_probability: float = 0.70,
    minimum_contact_fraction: float = 0.60,
) -> dict[str, Any]:
    """Fuse only frame-bound auxiliary evidence around SEARCH tracks.

    The result remains a candidate.  It deliberately lacks cleaner-capacity
    and hazard-clear evidence and therefore can never authorize promotion or
    motion by itself.
    """

    search.validate()
    if not search.model.sha256:
        raise ValueError("SEARCH fusion requires a model SHA-256")
    if (
        not isinstance(now_monotonic_ns, int)
        or isinstance(now_monotonic_ns, bool)
        or now_monotonic_ns < search.publish_monotonic_ns
    ):
        raise ValueError("fusion now clock precedes SEARCH publication")
    if not math.isfinite(maximum_age_ms) or maximum_age_ms < 0:
        raise ValueError("maximum fusion age must be finite and nonnegative")
    age_ms = (now_monotonic_ns - search.capture_monotonic_ns) / 1_000_000.0
    if age_ms > maximum_age_ms:
        raise ValueError("SEARCH frame is too stale for candidate fusion")
    if not 0.0 < minimum_refine_iou <= 1.0:
        raise ValueError("minimum_refine_iou must be in (0, 1]")
    for value in (minimum_traversable_probability, minimum_contact_fraction):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("surface thresholds must be in [0, 1]")
    allowed_search = frozenset(str(name) for name in search_classes)
    if not allowed_search or any(not name.strip() for name in allowed_search):
        raise ValueError("search_classes must contain non-empty names")

    refine_detections: tuple[Detection, ...] = ()
    refine_sha: str | None = None
    if refine is not None:
        refine.validate()
        if not refine.model.sha256:
            raise ValueError("REFINE fusion requires a model SHA-256")
        _validate_same_image(search, refine)
        refine_detections = refine.detections
        refine_sha = refine.model.sha256

    surface_by_target: dict[str, SurfaceContactEvidence] = {}
    surface_sha: str | None = None
    for evidence in surface:
        evidence.validate()
        if (
            evidence.source != search.source
            or evidence.frame_seq != search.frame_seq
            or evidence.capture_monotonic_ns != search.capture_monotonic_ns
        ):
            raise ValueError("surface evidence is not bound to the SEARCH frame")
        if evidence.target_id in surface_by_target:
            raise ValueError("surface evidence target IDs must be unique")
        if surface_sha is not None and surface_sha != evidence.model_sha256:
            raise ValueError("one fusion result cannot mix surface model versions")
        surface_sha = evidence.model_sha256
        surface_by_target[evidence.target_id] = evidence

    used_refine: set[int] = set()
    candidates: list[dict[str, Any]] = []
    ignored = {"non_search_class": 0}
    for detection in search.detections:
        if detection.class_name not in allowed_search:
            ignored["non_search_class"] += 1
            continue
        choices: list[tuple[float, float, int, Detection]] = []
        for index, detail in enumerate(refine_detections):
            if index in used_refine:
                continue
            overlap = _iou(detection.bbox_xyxy_px, detail.bbox_xyxy_px)
            if overlap >= minimum_refine_iou:
                choices.append((overlap * detail.score, overlap, index, detail))
        refined: Detection | None = None
        refine_iou: float | None = None
        if choices:
            _, refine_iou, selected, refined = max(choices, key=lambda item: item[:2])
            used_refine.add(selected)
        contact = surface_by_target.get(detection.track_id)
        traversable: bool | None = None
        if contact is not None:
            traversable = (
                contact.traversable_probability >= minimum_traversable_probability
                and contact.valid_contact_fraction >= minimum_contact_fraction
            )
        missing_gates = ["within_cleaner_capacity", "hazard_clear"]
        if traversable is not True:
            missing_gates.insert(0, "traversable_surface")
        candidates.append({
            "target_id": detection.track_id,
            "search_class": detection.class_name,
            "search_score": float(detection.score),
            "bbox_xyxy_px": [float(value) for value in detection.bbox_xyxy_px],
            "position": detection.position.to_dict(),
            "refined_class": refined.class_name if refined is not None else None,
            "refined_score": float(refined.score) if refined is not None else None,
            "refine_iou": float(refine_iou) if refine_iou is not None else None,
            "traversable_surface": traversable,
            "traversable_probability": (
                float(contact.traversable_probability) if contact is not None else None
            ),
            "valid_contact_fraction": (
                float(contact.valid_contact_fraction) if contact is not None else None
            ),
            "promotion_ready": False,
            "missing_promotion_gates": missing_gates,
            "motion_authorized": False,
        })
    return {
        "schema": FUSION_SCHEMA,
        "source": search.source,
        "frame_id": search.frame_id,
        "frame_seq": search.frame_seq,
        "capture_monotonic_ns": search.capture_monotonic_ns,
        "fusion_monotonic_ns": now_monotonic_ns,
        "age_ms": age_ms,
        "model_lineage": {
            "search_sha256": search.model.sha256,
            "refine_sha256": refine_sha,
            "surface_sha256": surface_sha,
        },
        "candidates": candidates,
        "ignored": ignored,
        "unmatched_refine_detections": len(refine_detections) - len(used_refine),
        "obstacle_fusion": "separate_map_layer_only",
        "promotion_ready": False,
        "motion_authorized": False,
    }
