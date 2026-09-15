import unittest

from cleaner_vision.dynamic_tracking import (
    DynamicObservation,
    DynamicObstacleTracker,
    DynamicTrackerConfig,
)


class DynamicTrackerTests(unittest.TestCase):
    def test_two_map_observations_create_bounded_constant_velocity_prediction(self):
        tracker = DynamicObstacleTracker(DynamicTrackerConfig(velocity_smoothing=1.0))
        first = tracker.update(1.0, [
            DynamicObservation("dynamic_obstacle", 1.0, 0.0, 0.9, "track-000001")
        ])
        self.assertEqual(first.predictions, ())
        second = tracker.update(1.5, [
            DynamicObservation("dynamic_obstacle", 1.5, 0.0, 0.8, "track-000001")
        ])
        self.assertEqual(len(second.predictions), 1)
        prediction = second.predictions[0]
        self.assertAlmostEqual(prediction.speed_mps, 1.0)
        self.assertGreater(prediction.points[-1].x_m, prediction.current_xy_m[0])
        self.assertGreater(prediction.points[-1].radius_m, prediction.points[0].radius_m)
        self.assertFalse(second.to_dict()["motion_authorized"])

    def test_different_external_ids_are_never_spatially_merged(self):
        tracker = DynamicObstacleTracker()
        tracker.update(1.0, [
            DynamicObservation("dynamic_obstacle", 1.0, 0.0, 0.9, "track-000001")
        ])
        update = tracker.update(1.1, [
            DynamicObservation("dynamic_obstacle", 1.01, 0.0, 0.9, "track-000002")
        ])
        self.assertEqual(update.matched_observations, 0)
        self.assertEqual(update.new_tracks, 1)
        self.assertEqual(update.active_tracks, 2)

    def test_impossible_speed_is_rejected_not_reborn_as_new_track(self):
        tracker = DynamicObstacleTracker(DynamicTrackerConfig(maximum_speed_mps=2.0))
        tracker.update(1.0, [
            DynamicObservation("dynamic_obstacle", 1.0, 0.0, 0.9, "track-000001")
        ])
        update = tracker.update(1.1, [
            DynamicObservation("dynamic_obstacle", 4.0, 0.0, 0.9, "track-000001")
        ])
        self.assertEqual(update.rejected_observations, 1)
        self.assertEqual(update.new_tracks, 0)
        self.assertEqual(update.active_tracks, 1)


if __name__ == "__main__":
    unittest.main()
