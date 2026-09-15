from __future__ import annotations

from dataclasses import dataclass, field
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
            self.track_timeout_s,
            self.maximum_association_distance_m,
            self.maximum_speed_mps,
            self.prediction_horizon_s,
            self.prediction_step_s,
            self.base_uncertainty_radius_m,
            self.uncertainty_growth_mps,
            self.confidence_half_life_s,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("dynamic-tracker limits must be positive and finite")
        if self.prediction_step_s > self.prediction_horizon_s:
            raise ValueError("prediction step cannot exceed the horizon")
        if not math.isfinite(self.velocity_smoothing) or not 0.0 < self.velocity_smoothing <= 1.0:
            raise ValueError("velocity_smoothing must be in (0, 1]")


@dataclass(frozen=True)
class DynamicObservation:
    label: str
    x_m: float
    y_m: float
    score: float
    external_track_id: int | None = None

    def validate(self) -> None:
        if not self.label:
            raise ValueError("dynamic observation label cannot be empty")
        if not all(math.isfinite(value) for value in (self.x_m, self.y_m, self.score)):
            raise ValueError("dynamic observation values must be finite")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("dynamic observation score must be in [0, 1]")
        if self.external_track_id is not None and (
            not isinstance(self.external_track_id, int) or isinstance(self.external_track_id, bool)
            or self.external_track_id < 0
        ):
            raise ValueError("external track ID must be a nonnegative integer")


@dataclass(frozen=True)
class PredictedTrackPoint:
    offset_s: float
    x_m: float
    y_m: float
    radius_m: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "offset_s": self.offset_s,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "radius_m": self.radius_m,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class DynamicTrackPrediction:
    track_id: int
    external_track_id: int | None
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
            "schema": "sanitation-dynamic-tracker-update/1",
            "timestamp_s": self.timestamp_s,
            "active_tracks": self.active_tracks,
            "matched_observations": self.matched_observations,
            "new_tracks": self.new_tracks,
            "rejected_observations": self.rejected_observations,
            "predictions": [prediction.to_dict() for prediction in self.predictions],
        }


@dataclass
class _Track:
    track_id: int
    label: str
    x_m: float
    y_m: float
    timestamp_s: float
    score: float
    external_track_id: int | None = None
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    hits: int = 1


class DynamicObstacleTracker:
    """Greedy constant-velocity tracker in map coordinates.

    It consumes projected ground-contact centres, so camera ego-motion has
    already been removed by the synchronized vehicle pose. External tracker
    IDs are honored when available; otherwise label-aware nearest predicted
    position association is used.
    """

    def __init__(self, config: DynamicTrackerConfig | None = None):
        self.config = config or DynamicTrackerConfig()
        self.config.validate()
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._last_timestamp_s: float | None = None

    @property
    def active_tracks(self) -> int:
        return len(self._tracks)

    def _new_track(self, observation: DynamicObservation, timestamp_s: float) -> None:
        if len(self._tracks) >= self.config.maximum_tracks:
            oldest = min(self._tracks.values(), key=lambda track: (track.timestamp_s, track.track_id))
            del self._tracks[oldest.track_id]
        track = _Track(
            track_id=self._next_track_id,
            label=observation.label,
            x_m=observation.x_m,
            y_m=observation.y_m,
            timestamp_s=timestamp_s,
            score=observation.score,
            external_track_id=observation.external_track_id,
        )
        self._tracks[track.track_id] = track
        self._next_track_id += 1

    def _prediction(self, track: _Track, timestamp_s: float) -> DynamicTrackPrediction:
        age_s = timestamp_s - track.timestamp_s
        current_x = track.x_m + track.vx_mps * age_s
        current_y = track.y_m + track.vy_mps * age_s
        current_score = track.score * 0.5 ** (age_s / self.config.confidence_half_life_s)
        points = []
        steps = int(math.floor(self.config.prediction_horizon_s / self.config.prediction_step_s + 1e-9))
        for index in range(1, steps + 1):
            offset = index * self.config.prediction_step_s
            confidence = current_score * 0.5 ** (offset / self.config.confidence_half_life_s)
            points.append(PredictedTrackPoint(
                offset_s=offset,
                x_m=current_x + track.vx_mps * offset,
                y_m=current_y + track.vy_mps * offset,
                radius_m=(
                    self.config.base_uncertainty_radius_m
                    + self.config.uncertainty_growth_mps * offset
                ),
                confidence=confidence,
            ))
        speed = math.hypot(track.vx_mps, track.vy_mps)
        return DynamicTrackPrediction(
            track_id=track.track_id,
            external_track_id=track.external_track_id,
            label=track.label,
            current_xy_m=(current_x, current_y),
            velocity_xy_mps=(track.vx_mps, track.vy_mps),
            speed_mps=speed,
            hits=track.hits,
            score=current_score,
            observation_age_s=age_s,
            points=tuple(points),
        )

    def update(
        self,
        timestamp_s: float,
        observations: Iterable[DynamicObservation],
    ) -> DynamicTrackerUpdate:
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("dynamic-tracker timestamp must be nonnegative and finite")
        if self._last_timestamp_s is not None and timestamp <= self._last_timestamp_s:
            raise ValueError("dynamic-tracker timestamps must be strictly increasing")
        self._last_timestamp_s = timestamp
        rows = list(observations)
        for row in rows:
            row.validate()
        external_ids = [row.external_track_id for row in rows if row.external_track_id is not None]
        if len(external_ids) != len(set(external_ids)):
            raise ValueError("external dynamic track IDs must be unique within one frame")
        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if timestamp - track.timestamp_s <= self.config.track_timeout_s
        }

        unmatched_tracks = set(self._tracks)
        unmatched_observations = set(range(len(rows)))
        pairs: list[tuple[float, int, int]] = []
        for observation_index, observation in enumerate(rows):
            for track_id, track in self._tracks.items():
                if track.label != observation.label:
                    continue
                if observation.external_track_id is not None:
                    if track.external_track_id != observation.external_track_id:
                        continue
                    external_match = True
                elif track.external_track_id is not None:
                    continue
                else:
                    external_match = False
                dt = timestamp - track.timestamp_s
                predicted_x = track.x_m + track.vx_mps * dt
                predicted_y = track.y_m + track.vy_mps * dt
                distance = math.hypot(observation.x_m - predicted_x, observation.y_m - predicted_y)
                gate = self.config.maximum_association_distance_m + self.config.maximum_speed_mps * dt
                if external_match or distance <= gate:
                    pairs.append((distance, track_id, observation_index))
        matches: list[tuple[int, int]] = []
        for _, track_id, observation_index in sorted(pairs):
            if track_id in unmatched_tracks and observation_index in unmatched_observations:
                unmatched_tracks.remove(track_id)
                unmatched_observations.remove(observation_index)
                matches.append((track_id, observation_index))

        matched = 0
        rejected = 0
        for track_id, observation_index in matches:
            track = self._tracks[track_id]
            observation = rows[observation_index]
            dt = timestamp - track.timestamp_s
            measured_vx = (observation.x_m - track.x_m) / dt
            measured_vy = (observation.y_m - track.y_m) / dt
            if math.hypot(measured_vx, measured_vy) > self.config.maximum_speed_mps:
                rejected += 1
                continue
            alpha = self.config.velocity_smoothing
            track.vx_mps = alpha * measured_vx + (1.0 - alpha) * track.vx_mps
            track.vy_mps = alpha * measured_vy + (1.0 - alpha) * track.vy_mps
            track.x_m = observation.x_m
            track.y_m = observation.y_m
            track.timestamp_s = timestamp
            track.score = 0.5 * track.score + 0.5 * observation.score
            track.hits += 1
            if observation.external_track_id is not None:
                track.external_track_id = observation.external_track_id
            matched += 1

        # Rejected matched observations are not silently turned into a new
        # track: a physically impossible jump remains a rejected measurement.
        matched_observation_ids = {observation_index for _, observation_index in matches}
        new_tracks = 0
        for observation_index in sorted(unmatched_observations):
            if observation_index in matched_observation_ids:
                continue
            self._new_track(rows[observation_index], timestamp)
            new_tracks += 1

        predictions = tuple(
            self._prediction(track, timestamp)
            for track in sorted(self._tracks.values(), key=lambda item: item.track_id)
            if track.hits >= self.config.confirmation_hits
        )
        return DynamicTrackerUpdate(
            timestamp_s=timestamp,
            predictions=predictions,
            active_tracks=len(self._tracks),
            matched_observations=matched,
            new_tracks=new_tracks,
            rejected_observations=rejected,
        )
