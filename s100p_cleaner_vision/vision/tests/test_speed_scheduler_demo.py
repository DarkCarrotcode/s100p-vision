import unittest

from cleaner_vision.speed_scheduler_demo import build_report


class SpeedSchedulerDemoTests(unittest.TestCase):
    def test_scenarios_match_declared_spatial_sampling_and_role_invariants(self) -> None:
        report = build_report()
        scenarios = report["scenarios"]
        self.assertEqual(
            scenarios["low_speed_candidate_refinement"]["decisions"][0]["roles"],
            ["obstacle", "search", "refine"],
        )
        cruise = scenarios["cruise_safety_first"]["decisions"]
        self.assertEqual(cruise[0]["roles"], ["obstacle", "search"])
        self.assertTrue(cruise[0]["optional_models_suppressed_for_speed"])
        self.assertAlmostEqual(cruise[1]["obstacle_distance_since_last_sample_m"], 0.0804)
        self.assertTrue(cruise[1]["obstacle_spatial_sampling_met"])
        excessive = scenarios["camera_cadence_too_low_for_speed"]["decisions"]
        self.assertEqual(excessive[0]["required_obstacle_fps"], 20.0)
        self.assertAlmostEqual(excessive[1]["obstacle_distance_since_last_sample_m"], 0.12)
        self.assertFalse(excessive[1]["obstacle_spatial_sampling_met"])
        stale = scenarios["stale_speed_sample"]["decision"]
        self.assertTrue(stale["speed_sample_stale"])
        self.assertEqual(stale["required_obstacle_fps"], 50.0)
        self.assertFalse(stale["obstacle_spatial_sampling_met"])
        self.assertFalse(report["target_vehicle_qualified"])
        self.assertFalse(report["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
