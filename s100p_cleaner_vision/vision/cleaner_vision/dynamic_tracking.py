from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class DynamicTrackerConfig:
    maximum_tracks: int = 64
    confirmation_hits: int = 2
    track_timeout_s: float = 1.0
    maximum_association_distance_m: float = 0.80
    maximum_speed_mps: float = 5.0
    velocity_smoothing: float = 0.60
    prediction_horizon_s: float = 2.0
    prediction_step_s: float = 0.25
    base_uncertainty_radius_m: float = 0.25
    uncertainty_growth_mps: float = 0.20
    confidence_half_life_s: float = 3.0

    def validate(self) -> None:
        if self.maximum_tracks < 1 or self.confirmation_hits < 2:
            raise ValueError("tracker requires at least one track and two confirmation hits")
        positive = (
            self.track_timeout_s, self.maximum_association_distance_m,
            self.maximum_speed_mps, self.prediction_horizon_s,
            self.prediction_step_s, self.base_uncertainty_radius_m,
            self.uncertainty_growth_mps, self.confidence_half_life_s,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("dynamic-tracker limits must be positive and finite")
        if self.prediction_step_s > self.prediction_horizon_s:
            raise ValueError("prediction step cannot exceed prediction horizon")
        if not math.isfinite(self.velocity_smoothing) or not 0.0 < self.velocity_smoothing <= 1.0:
            raise ValueError("velocity smoothing must be in (0, 1]")


@dataclass(frozen=True)
class DynamicObservation:
    label: str
    x_m: float
    y_m: float
    score: float
    external_track_id: str

    def validate(self) -> None:
        if not self.label.strip() or not self.external_track_id.startswith("track-"):
            raise ValueError("dynamic observation identity is invalid")
        if not all(math.isfinite(value) for value in (self.x_m, self.y_m, self.score)):
            raise ValueError("dynamic observation values must be finite")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("dynamic observation score must be in [0, 1]")


@dataclass(frozen=True)
class PredictedTrackPoint:
    offset_s: float
    x_m: float
    y_m: float
    radius_m: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "offset_s": self.offset_s, "x_m": self.x_m, "y_m": self.y_m,
            "radius_m": self.radius_m, "confidence": self.confidence,
        }


@dataclass(frozen=True)
class DynamicTrackPrediction:
    track_id: int
    external_track_id: str
    label: str
    current_xy_m: tuple[float, float]
    velocity_xy_mps: tuple[float, float]
    speed_mps: float
    hits: int
    score: float
    observation_age_s: float
    points: tuple[PredictedTrackPoint, ...]

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "external_track_id": self.external_track_id,
            "label": self.label,
            "current_xy_m": list(self.current_xy_m),
            "velocity_xy_mps": list(self.velocity_xy_mps),
            "speed_mps": self.speed_mps,
            "hits": self.hits,
            "score": self.score,
            "observation_age_s": self.observation_age_s,
            "points": [point.to_dict() for point in self.points],
        }


@dataclass(frozen=True)
class DynamicTrackerUpdate:
    timestamp_s: float
    predictions: tuple[DynamicTrackPrediction, ...]
    active_tracks: int
    matched_observations: int
    new_tracks: int
    rejected_observations: int

    def to_dict(self) -> dict:
        return {
            "schema": "cleaner.vision-dynamic-tracker-update/1.0",
            "timestamp_s": self.timestamp_s,
            "active_tracks": self.active_tracks,
            "matched_observations": self.matched_observations,
            "new_tracks": self.new_tracks,
            "rejected_observations": self.rejected_observations,
            "predictions": [item.to_dict() for item in self.predictions],
            "motion_authorized": False,
        }


@dataclass
class _Track:
    track_id: int
    label: str
    external_track_id: str
    x_m: float
    y_m: float
    timestamp_s: float
    score: float
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    hits: int = 1


class DynamicObstacleTracker:
    """Constant-velocity tracker after camera ego-motion was removed."""

    def __init__(self, config: DynamicTrackerConfig | None = None) -> None:
        self.config = config or DynamicTrackerConfig()
        self.config.validate()
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._last_timestamp_s: float | None = None

    def _new(self, row: DynamicObservation, timestamp: float) -> None:
        if len(self._tracks) >= self.config.maximum_tracks:
            oldest = min(self._tracks.values(), key=lambda item: (item.timestamp_s, item.track_id))
            del self._tracks[oldest.track_id]
        track = _Track(
            self._next_track_id, row.label, row.external_track_id,
            row.x_m, row.y_m, timestamp, row.score,
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1

    def _prediction(self, track: _Track, timestamp: float) -> DynamicTrackPrediction:
        age = timestamp - track.timestamp_s
        current_x = track.x_m + track.vx_mps * age
        current_y = track.y_m + track.vy_mps * age
        score = track.score * 0.5 ** (age / self.config.confidence_half_life_s)
        steps = int(self.config.prediction_horizon_s / self.config.prediction_step_s)
        points = tuple(
            PredictedTrackPoint(
                offset_s=index * self.config.prediction_step_s,
                x_m=current_x + track.vx_mps * index * self.config.prediction_step_s,
                y_m=current_y + track.vy_mps * index * self.config.prediction_step_s,
                radius_m=self.config.base_uncertainty_radius_m
                + self.config.uncertainty_growth_mps * index * self.config.prediction_step_s,
                confidence=score * 0.5 ** (
                    index * self.config.prediction_step_s / self.config.confidence_half_life_s
                ),
            )
            for index in range(1, steps + 1)
        )
        return DynamicTrackPrediction(
            track.track_id, track.external_track_id, track.label,
            (current_x, current_y), (track.vx_mps, track.vy_mps),
            math.hypot(track.vx_mps, track.vy_mps), track.hits, score, age, points,
        )

    def update(
        self, timestamp_s: float, observations: Iterable[DynamicObservation]
    ) -> DynamicTrackerUpdate:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("dynamic tracker timestamp must be finite and nonnegative")
        if self._last_timestamp_s is not None and timestamp <= self._last_timestamp_s:
            raise ValueError("dynamic tracker timestamps must strictly increase")
        rows = list(observations)
        for row in rows:
            row.validate()
        external_ids = [row.external_track_id for row in rows]
        if len(external_ids) != len(set(external_ids)):
            raise ValueError("dynamic external track IDs must be unique in one frame")
        self._last_timestamp_s = timestamp
        self._tracks = {
            key: value for key, value in self._tracks.items()
            if timestamp - value.timestamp_s <= self.config.track_timeout_s
        }
        unmatched_tracks = set(self._tracks)
        unmatched_rows = set(range(len(rows)))
        pairs: list[tuple[int, float, int, int]] = []
        for row_index, row in enumerate(rows):
            for track_id, track in self._tracks.items():
                if track.label != row.label:
                    continue
                dt = timestamp - track.timestamp_s
                predicted = (track.x_m + track.vx_mps * dt, track.y_m + track.vy_mps * dt)
                distance = math.dist(predicted, (row.x_m, row.y_m))
                exact_external = track.external_track_id == row.external_track_id
                # Every cleaner-vision observation has a stable external ID.
                # Never merge different IDs merely because their map points
                # are close (e.g. two pedestrians crossing).
                if exact_external:
                    pairs.append((0 if exact_external else 1, distance, track_id, row_index))
        matches: list[tuple[int, int]] = []
        for _external_priority, _distance, track_id, row_index in sorted(pairs):
            if track_id in unmatched_tracks and row_index in unmatched_rows:
                unmatched_tracks.remove(track_id)
                unmatched_rows.remove(row_index)
                matches.append((track_id, row_index))
        matched = rejected = 0
        for track_id, row_index in matches:
            track, row = self._tracks[track_id], rows[row_index]
            dt = timestamp - track.timestamp_s
            measured = ((row.x_m - track.x_m) / dt, (row.y_m - track.y_m) / dt)
            if math.hypot(*measured) > self.config.maximum_speed_mps:
                rejected += 1
                continue
            alpha = self.config.velocity_smoothing
            track.vx_mps = alpha * measured[0] + (1 - alpha) * track.vx_mps
            track.vy_mps = alpha * measured[1] + (1 - alpha) * track.vy_mps
            track.x_m, track.y_m, track.timestamp_s = row.x_m, row.y_m, timestamp
            track.score = (track.score + row.score) / 2
            track.external_track_id = row.external_track_id
            track.hits += 1
            matched += 1
        new_tracks = 0
        for row_index in sorted(unmatched_rows):
            self._new(rows[row_index], timestamp)
            new_tracks += 1
        predictions = tuple(
            self._prediction(track, timestamp)
            for track in sorted(self._tracks.values(), key=lambda item: item.track_id)
            if track.hits >= self.config.confirmation_hits
        )
        return DynamicTrackerUpdate(
            timestamp, predictions, len(self._tracks), matched, new_tracks, rejected
        )
