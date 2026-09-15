from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .protocol import Detection, Position


@dataclass(frozen=True)
class CandidateDetection:
    class_id: int
    class_name: str
    score: float
    bbox_xyxy_px: tuple[float, float, float, float]
    polygon_xy_px: tuple[tuple[float, float], ...] = ()

    def validate(self) -> None:
        if not isinstance(self.class_id, int) or isinstance(self.class_id, bool) or self.class_id < 0:
            raise ValueError("candidate class_id must be nonnegative")
        if not self.class_name.strip():
            raise ValueError("candidate class_name must be non-empty")
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("candidate score must be in [0, 1]")
        x1, y1, x2, y2 = self.bbox_xyxy_px
        if not all(math.isfinite(value) for value in self.bbox_xyxy_px) or not (x1 < x2 and y1 < y2):
            raise ValueError("candidate bbox must have finite positive area")
        if self.polygon_xy_px:
            if len(self.polygon_xy_px) < 3:
                raise ValueError("candidate polygon requires at least three points")
            for point in self.polygon_xy_px:
                if len(point) != 2 or not all(math.isfinite(value) for value in point):
                    raise ValueError("candidate polygon points must be finite UV pairs")
                if not (x1 - 1e-6 <= point[0] <= x2 + 1e-6 and y1 - 1e-6 <= point[1] <= y2 + 1e-6):
                    raise ValueError("candidate polygon must lie inside its bbox")

    def contact_band_pixels(
        self, maximum_points: int = 17
    ) -> tuple[tuple[float, float], ...]:
        """Sample the lowest polygon envelope without projecting its body."""
        if maximum_points < 3:
            raise ValueError("maximum_points must be at least three")
        x1, _y1, x2, y2 = self.bbox_xyxy_px
        if len(self.polygon_xy_px) < 3:
            return ((x1, y2), ((x1 + x2) / 2.0, y2), (x2, y2))
        left_x = min(point[0] for point in self.polygon_xy_px)
        right_x = max(point[0] for point in self.polygon_xy_px)
        span = right_x - left_x
        if span <= 1e-9:
            return ((x1, y2), ((x1 + x2) / 2.0, y2), (x2, y2))
        sample_count = min(maximum_points, max(3, int(math.ceil(span / 16.0)) + 1))
        edges = list(zip(
            self.polygon_xy_px,
            self.polygon_xy_px[1:] + self.polygon_xy_px[:1],
        ))
        result: list[tuple[float, float]] = []
        for index in range(sample_count):
            x = left_x + span * index / (sample_count - 1)
            intersections: list[float] = []
            for first, second in edges:
                edge_x1, edge_y1 = first
                edge_x2, edge_y2 = second
                if x < min(edge_x1, edge_x2) - 1e-9 or x > max(edge_x1, edge_x2) + 1e-9:
                    continue
                delta = edge_x2 - edge_x1
                if abs(delta) <= 1e-9:
                    if abs(x - edge_x1) <= 1e-9:
                        intersections.extend((edge_y1, edge_y2))
                    continue
                fraction = (x - edge_x1) / delta
                if -1e-9 <= fraction <= 1.0 + 1e-9:
                    intersections.append(edge_y1 + fraction * (edge_y2 - edge_y1))
            if intersections:
                result.append((float(x), float(max(intersections))))
        if len(result) < 3:
            return ((x1, y2), ((x1 + x2) / 2.0, y2), (x2, y2))
        return tuple(result)


@dataclass
class _Track:
    track_id: str
    class_id: int
    bbox: tuple[float, float, float, float]
    missed: int = 0
    velocity_xy_px: tuple[float, float] = (0.0, 0.0)


def bbox_iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


class IouTracker:
    """Small deterministic motion-aware tracker for metadata continuity.

    Association uses IoU when boxes overlap and a constant-velocity centre
    prediction for small fast-moving objects whose per-frame displacement can
    exceed their box width. It is class-aware and bounded. It does not claim
    ReID across long occlusions; a target that exceeds ``max_missed_frames``
    gets a new ID.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_missed_frames: int = 3,
        center_gate_box_diagonals: float = 2.5,
        center_gate_image_fraction: float = 0.06,
        starting_id: int = 1,
    ) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in (0, 1]")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames must be nonnegative")
        if center_gate_box_diagonals <= 0.0 or center_gate_image_fraction <= 0.0:
            raise ValueError("centre-distance gates must be positive")
        if (
            not isinstance(starting_id, int)
            or isinstance(starting_id, bool)
            or starting_id < 1
        ):
            raise ValueError("tracker starting_id must be a positive integer")
        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = int(max_missed_frames)
        self.center_gate_box_diagonals = float(center_gate_box_diagonals)
        self.center_gate_image_fraction = float(center_gate_image_fraction)
        self._next_id = starting_id
        self._tracks: dict[str, _Track] = {}

    def _allocate(self, candidate: CandidateDetection) -> _Track:
        track_id = f"track-{self._next_id:06d}"
        self._next_id += 1
        return _Track(track_id, candidate.class_id, candidate.bbox_xyxy_px)

    def update(
        self,
        candidates: Iterable[CandidateDetection],
        *,
        image_width: int,
        image_height: int,
        positions: Iterable[Position] | None = None,
    ) -> tuple[Detection, ...]:
        values = list(candidates)
        for item in values:
            item.validate()
        locations = list(positions) if positions is not None else [Position.invalid()] * len(values)
        if len(locations) != len(values):
            raise ValueError("positions must match candidate count")
        for position in locations:
            position.validate()

        def centre(box: tuple[float, float, float, float]) -> tuple[float, float]:
            return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

        possible: list[tuple[float, str, int]] = []
        for index, candidate in enumerate(values):
            for track_id, track in self._tracks.items():
                if track.class_id != candidate.class_id:
                    continue
                overlap = bbox_iou(track.bbox, candidate.bbox_xyxy_px)
                old_x, old_y = centre(track.bbox)
                new_x, new_y = centre(candidate.bbox_xyxy_px)
                steps = track.missed + 1
                predicted_x = old_x + track.velocity_xy_px[0] * steps
                predicted_y = old_y + track.velocity_xy_px[1] * steps
                distance = math.hypot(new_x - predicted_x, new_y - predicted_y)
                old_diagonal = math.hypot(
                    track.bbox[2] - track.bbox[0], track.bbox[3] - track.bbox[1]
                )
                new_diagonal = math.hypot(
                    candidate.bbox_xyxy_px[2] - candidate.bbox_xyxy_px[0],
                    candidate.bbox_xyxy_px[3] - candidate.bbox_xyxy_px[1],
                )
                gate = max(
                    8.0,
                    min(
                        self.center_gate_box_diagonals * max(old_diagonal, new_diagonal),
                        self.center_gate_image_fraction * math.hypot(image_width, image_height),
                    ),
                )
                if overlap >= self.iou_threshold or distance <= gate:
                    # Lower cost is better. Strong overlap wins, then the
                    # normalized distance to the predicted centre.
                    possible.append((distance / gate - 2.0 * overlap, track_id, index))
        used_tracks: set[str] = set()
        used_candidates: set[int] = set()
        assignments: dict[int, _Track] = {}
        for _, track_id, index in sorted(possible):
            if track_id in used_tracks or index in used_candidates:
                continue
            track = self._tracks[track_id]
            previous_x, previous_y = centre(track.bbox)
            current_x, current_y = centre(values[index].bbox_xyxy_px)
            measured_velocity = (
                (current_x - previous_x) / (track.missed + 1),
                (current_y - previous_y) / (track.missed + 1),
            )
            track.velocity_xy_px = (
                0.5 * track.velocity_xy_px[0] + 0.5 * measured_velocity[0],
                0.5 * track.velocity_xy_px[1] + 0.5 * measured_velocity[1],
            )
            track.bbox = values[index].bbox_xyxy_px
            track.missed = 0
            assignments[index] = track
            used_tracks.add(track_id)
            used_candidates.add(index)

        for index, candidate in enumerate(values):
            if index not in assignments:
                track = self._allocate(candidate)
                self._tracks[track.track_id] = track
                assignments[index] = track
                used_tracks.add(track.track_id)

        for track_id in list(self._tracks):
            if track_id in used_tracks:
                continue
            self._tracks[track_id].missed += 1
            if self._tracks[track_id].missed > self.max_missed_frames:
                del self._tracks[track_id]

        output = []
        for index, candidate in enumerate(values):
            x1, y1, x2, y2 = candidate.bbox_xyxy_px
            output.append(Detection(
                track_id=assignments[index].track_id,
                class_id=candidate.class_id,
                class_name=candidate.class_name,
                score=candidate.score,
                bbox_xyxy_px=candidate.bbox_xyxy_px,
                bbox_xyxy_norm=(
                    x1 / image_width,
                    y1 / image_height,
                    x2 / image_width,
                    y2 / image_height,
                ),
                position=locations[index],
                polygon_xy_px=candidate.polygon_xy_px,
                polygon_xy_norm=tuple(
                    (u / image_width, v / image_height)
                    for u, v in candidate.polygon_xy_px
                ),
            ))
        return tuple(output)
