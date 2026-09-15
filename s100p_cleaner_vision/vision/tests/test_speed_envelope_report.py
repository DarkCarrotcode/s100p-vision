from pathlib import Path
import unittest

from cleaner_vision.speed_envelope_report import build_speed_envelope_report


ROOT = Path(__file__).resolve().parents[1]


class SpeedEnvelopeReportTests(unittest.TestCase):
    def test_flat_ground_envelope_is_monotonic_and_fail_closed(self):
        report = build_speed_envelope_report(
            ROOT / "config" / "speed_governor_profile_candidate_v1.json"
        )
        self.assertEqual(report["schema"], "cleaner.vision-speed-envelope-evidence/1.0")
        self.assertTrue(all(report["assertions"].values()))
        rows = report["fresh_envelope"]
        stationary = [
            row for row in rows if row["obstacle_closing_speed_mps"] == 0.0
        ]
        closing = [
            row for row in rows if row["obstacle_closing_speed_mps"] == 0.8
        ]
        self.assertEqual(len(stationary), 8)
        self.assertEqual(len(closing), 8)
        self.assertLess(stationary[2]["engineering_preview_speed_cap_mps"], stationary[-1]["engineering_preview_speed_cap_mps"])
        self.assertLessEqual(closing[4]["engineering_preview_speed_cap_mps"], stationary[4]["engineering_preview_speed_cap_mps"])
        for case in report["fail_closed_cases"].values():
            self.assertEqual(case["enforced_speed_cap_mps"], 0.0)
            self.assertFalse(case["motion_authorized"])
        self.assertFalse(report["limitations"]["motion_authorized"])
        self.assertFalse(report["limitations"]["controller_commands_exposed"])


if __name__ == "__main__":
    unittest.main()
