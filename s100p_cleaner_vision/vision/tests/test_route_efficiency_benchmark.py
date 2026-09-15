import unittest

from cleaner_vision.route_efficiency_benchmark import build_route_efficiency_report


class RouteEfficiencyBenchmarkTests(unittest.TestCase):
    def test_optimized_route_reduces_distance_and_energy_without_motion(self):
        report = build_route_efficiency_report()
        self.assertEqual(report["schema"], "cleaner.vision-route-efficiency-benchmark/1.0")
        self.assertGreater(report["improvement"]["distance_percent"], 10.0)
        self.assertGreater(report["improvement"]["energy_percent"], 10.0)
        self.assertEqual(len(report["optimized"]["target_order"]), 4)
        self.assertNotEqual(
            report["baseline"]["target_order"], report["optimized"]["target_order"]
        )
        self.assertFalse(report["controller_commands_exposed"])
        self.assertFalse(report["motion_authorized"])
        self.assertFalse(report["energy_model_qualified_for_target_vehicle"])
        avoidance = report["obstacle_avoidance"]
        self.assertTrue(avoidance["direct_line_blocked"])
        self.assertEqual(avoidance["blocked_path_cells"], 0)
        self.assertEqual(avoidance["blocked_smoothed_segments"], 0)
        self.assertGreater(avoidance["maximum_lateral_deviation_m"], 1.0)
        self.assertGreater(avoidance["controller_commands_withheld"], 0)


if __name__ == "__main__":
    unittest.main()
