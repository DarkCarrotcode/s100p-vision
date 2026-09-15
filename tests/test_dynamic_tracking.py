from __future__ import annotations

import pytest

from sanitation_vision.dynamic_tracking import (
    DynamicObservation,
    DynamicObstacleTracker,
    DynamicTrackerConfig,
)


def person(y_m: float, *, external_track_id: int | None = 7) -> DynamicObservation:
    return DynamicObservation("person", 4.0, y_m, 0.9, external_track_id)


def test_constant_velocity_prediction_crosses_future_vehicle_path() -> None:
    tracker = DynamicObstacleTracker(DynamicTrackerConfig(
        velocity_smoothing=1.0,
        prediction_horizon_s=3.0,
        prediction_step_s=0.25,
    ))
    first = tracker.update(0.0, [person(-3.0)])
    assert not first.predictions
    second = tracker.update(0.5, [person(-2.5)])
    assert len(second.predictions) == 1
    prediction = second.predictions[0]
    assert prediction.velocity_xy_mps == pytest.approx((0.0, 1.0))
    assert prediction.speed_mps == pytest.approx(1.0)
    assert prediction.points[-1].y_m == pytest.approx(0.5)
    assert prediction.points[-1].radius_m > prediction.points[0].radius_m
    assert prediction.points[-1].confidence < prediction.points[0].confidence


def test_impossible_jump_on_external_track_is_rejected_not_reidentified() -> None:
    tracker = DynamicObstacleTracker(DynamicTrackerConfig(maximum_speed_mps=3.0))
    tracker.update(0.0, [person(0.0)])
    update = tracker.update(0.1, [person(2.0)])
    assert update.rejected_observations == 1
    assert update.new_tracks == 0
    assert update.active_tracks == 1
    assert not update.predictions


def test_tracks_expire_and_empty_updates_remain_valid() -> None:
    tracker = DynamicObstacleTracker(DynamicTrackerConfig(track_timeout_s=0.5))
    tracker.update(0.0, [person(0.0)])
    update = tracker.update(0.6, [])
    assert update.active_tracks == 0
    assert not update.predictions


def test_unobserved_confirmed_track_is_propagated_to_current_update_time() -> None:
    tracker = DynamicObstacleTracker(DynamicTrackerConfig(
        velocity_smoothing=1.0,
        track_timeout_s=1.0,
    ))
    tracker.update(0.0, [person(-1.0)])
    tracker.update(0.5, [person(-0.5)])
    update = tracker.update(0.75, [])
    prediction = update.predictions[0]
    assert prediction.current_xy_m == pytest.approx((4.0, -0.25))
    assert prediction.points[0].y_m == pytest.approx(0.0)
    assert prediction.score < 0.9
    assert prediction.observation_age_s == pytest.approx(0.25)


def test_timestamps_and_observations_are_strictly_validated() -> None:
    tracker = DynamicObstacleTracker()
    tracker.update(1.0, [])
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update(1.0, [])
    with pytest.raises(ValueError, match="score"):
        DynamicObservation("person", 0.0, 0.0, 1.1).validate()
    with pytest.raises(ValueError, match="unique"):
        DynamicObstacleTracker().update(0.0, [person(0.0), person(1.0)])


def test_capacity_evicts_oldest_track_deterministically() -> None:
    tracker = DynamicObstacleTracker(DynamicTrackerConfig(maximum_tracks=2))
    tracker.update(0.0, [
        DynamicObservation("person", 1.0, 0.0, 0.8, 1),
        DynamicObservation("person", 2.0, 0.0, 0.8, 2),
    ])
    update = tracker.update(0.1, [DynamicObservation("person", 3.0, 0.0, 0.8, 3)])
    assert update.active_tracks == 2
    assert update.new_tracks == 1
