from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class Detection:
    """Model-independent 2D perception result.

    bbox_xyxy uses image pixels. polygon is an optional list of image-space
    (x, y) points for an instance mask contour.
    """

    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...] = field(default_factory=tuple)
    track_id: int | None = None
    dynamic: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Detection":
        box = tuple(float(x) for x in value["bbox_xyxy"])
        if len(box) != 4:
            raise ValueError("bbox_xyxy must contain four values")
        polygon = tuple(tuple(float(v) for v in point) for point in value.get("polygon", []))
        raw_track_id = value.get("track_id")
        track_id = None if raw_track_id is None else int(raw_track_id)
        if track_id is not None and track_id < 0:
            raise ValueError("track_id must be nonnegative")
        return cls(
            label=str(value["label"]),
            score=float(value["score"]),
            bbox_xyxy=box,  # type: ignore[arg-type]
            polygon=polygon,
            track_id=track_id,
            dynamic=bool(value.get("dynamic", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": self.score,
            "bbox_xyxy": list(self.bbox_xyxy),
            "polygon": [list(p) for p in self.polygon],
            "track_id": self.track_id,
            "dynamic": self.dynamic,
        }

    def contact_pixels(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return left, center and right ground-contact pixels.

        For a segmentation contour the lowest points are used. For a box the
        lower edge is used. The center is robust to a mildly truncated mask.
        """
        x1, _, x2, y2 = self.bbox_xyxy
        if not self.polygon:
            return (x1, y2), ((x1 + x2) / 2.0, y2), (x2, y2)
        max_y = max(p[1] for p in self.polygon)
        # Use the lowest 10% band instead of the single lowest contour point;
        # polygon simplification often leaves only one vertex at max_y.
        band = [p for p in self.polygon if p[1] >= max_y - max(3.0, 0.10 * (y2 - self.bbox_xyxy[1]))]
        left = min(band, key=lambda p: p[0])
        right = max(band, key=lambda p: p[0])
        center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
        return left, center, right

    def contact_band_pixels(
        self, maximum_points: int = 17
    ) -> tuple[tuple[float, float], ...]:
        """Sample the lowest image-space envelope of an instance contour.

        Only the lower silhouette can plausibly touch the road. Projecting the
        whole vertical mask would falsely paint a car/person body onto the
        ground, while reducing an irregular mask to three points discards a
        curved or diagonal contact edge. For each uniformly sampled image x,
        this method intersects every polygon edge and keeps the largest y.
        """
        if maximum_points < 3:
            raise ValueError("maximum_points must be at least three")
        if len(self.polygon) < 3:
            return self.contact_pixels()
        x_values = [point[0] for point in self.polygon]
        left_x, right_x = min(x_values), max(x_values)
        span = right_x - left_x
        if not math.isfinite(span) or span <= 1e-9:
            return self.contact_pixels()
        sample_count = min(
            maximum_points,
            max(3, int(math.ceil(span / 16.0)) + 1),
        )
        result: list[tuple[float, float]] = []
        edges = list(zip(self.polygon, self.polygon[1:] + self.polygon[:1]))
        for index in range(sample_count):
            x = left_x + span * index / (sample_count - 1)
            intersections: list[float] = []
            for first, second in edges:
                x1, y1 = first
                x2, y2 = second
                if x < min(x1, x2) - 1e-9 or x > max(x1, x2) + 1e-9:
                    continue
                dx = x2 - x1
                if abs(dx) <= 1e-9:
                    if abs(x - x1) <= 1e-9:
                        intersections.extend((y1, y2))
                    continue
                fraction = (x - x1) / dx
                if -1e-9 <= fraction <= 1.0 + 1e-9:
                    intersections.append(y1 + fraction * (y2 - y1))
            if intersections:
                result.append((float(x), float(max(intersections))))
        if len(result) < 3:
            return self.contact_pixels()
        return tuple(result)
