import unittest

from cleaner_vision.speed_governor import (
    PerceptionSpeedGovernor,
    SpeedGovernorConfig,
    required_stopping_distance_m,
)


def _config(**overrides):
    values = {
        "perception_rate_hz": 10.0,
        "perception_p99_s": 0.10,
        "command_latency_s": 0.10,
        "braking_deceleration_mps2": 1.0,
        "fixed_clearance_m": 0.5,
        "maximum_cruise_speed_mps": 2.0,
        "maximum_observation_age_s": 0.25,
        "provenance": {},
    }
    values.update(overrides)
    return SpeedGovernorConfig(**values)


def _decide(governor, distance, **overrides):
    values = {
        "nearest_obstacle_distance_m": distance,
        "obstacle_closing_speed_mps": 0.0,
        "observation_age_s": 0.0,
        "camera_calibration_qualified": True,
        "perception_profile_qualified": True,
        "braking_profile_qualified": True,
        "independent_collision_sensor_ready": True,
    }
    values.update(overrides)
    return governor.decide(**values)


class PerceptionSpeedGovernorTests(unittest.TestCase):
    def test_preview_cap_satisfies_stopping_distance_and_increases_with_range(self):
        governor = PerceptionSpeedGovernor(_config())
        near = _decide(governor, 1.2)
        far = _decide(governor, 3.0)
        self.assertGreater(far.engineering_preview_speed_cap_mps, near.engineering_preview_speed_cap_mps)
        self.assertLessEqual(near.required_distance_at_preview_cap_m, 1.2 + 1e-9)
        self.assertLessEqual(far.required_distance_at_preview_cap_m, 3.0 + 1e-9)
        self.assertFalse(far.motion_authorized)
        self.assertTrue(far.ready_for_external_motion_gate)

    def test_latency_and_closing_obstacle_reduce_cap(self):
        fast = PerceptionSpeedGovernor(_config(perception_p99_s=0.02))
        slow = PerceptionSpeedGovernor(_config(perception_p99_s=0.30))
        fast_decision = _decide(fast, 2.0)
        slow_decision = _decide(slow, 2.0)
        closing = _decide(fast, 2.0, obstacle_closing_speed_mps=0.8)
        self.assertLess(slow_decision.engineering_preview_speed_cap_mps, fast_decision.engineering_preview_speed_cap_mps)
        self.assertLess(closing.engineering_preview_speed_cap_mps, fast_decision.engineering_preview_speed_cap_mps)

    def test_missing_gate_or_stale_range_forces_enforced_zero(self):
        governor = PerceptionSpeedGovernor(_config())
        missing_sensor = _decide(governor, 3.0, independent_collision_sensor_ready=False)
        self.assertGreater(missing_sensor.engineering_preview_speed_cap_mps, 0.0)
        self.assertEqual(missing_sensor.enforced_speed_cap_mps, 0.0)
        self.assertIn("independent_collision_sensor_unavailable", missing_sensor.fail_closed_reasons)
        stale = _decide(governor, 3.0, observation_age_s=0.30)
        self.assertEqual(stale.engineering_preview_speed_cap_mps, 0.0)
        self.assertEqual(stale.enforced_speed_cap_mps, 0.0)

    def test_unavailable_distance_and_invalid_inputs_fail_closed(self):
        governor = PerceptionSpeedGovernor(_config())
        unavailable = _decide(governor, None)
        self.assertEqual(unavailable.enforced_speed_cap_mps, 0.0)
        self.assertIn("obstacle_distance_unavailable", unavailable.fail_closed_reasons)
        with self.assertRaises(ValueError):
            _decide(governor, -1.0)
        with self.assertRaises(ValueError):
            required_stopping_distance_m(
                1.0, reaction_latency_s=0.2,
                braking_deceleration_mps2=0.0,
            )

    def test_tampered_decision_is_rejected(self):
        decision = _decide(
            PerceptionSpeedGovernor(_config()), 2.0,
            independent_collision_sensor_ready=False,
        )
        from dataclasses import replace
        with self.assertRaisesRegex(ValueError, "failed speed gate"):
            replace(decision, enforced_speed_cap_mps=0.5).validate()


if __name__ == "__main__":
    unittest.main()
