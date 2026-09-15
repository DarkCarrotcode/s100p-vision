from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from cleaner_vision.preview_bridge import build_clean_point_preview_request
from cleaner_vision.targets import GarbageTarget, LocalizationEvidence, TargetPose


def selected_target(*, status="selected", frame="map", std=0.05, seen=1_000_000_000):
    return GarbageTarget(
        target_id="track-000042",
        class_name="litter",
        score=0.9,
        pose=TargetPose(frame, 3.25, -1.10, 0.0),
        localization=LocalizationEvidence("stereo_depth_plus_tf", std, seen),
        status=status,
    )


class PreviewBridgeTests(unittest.TestCase):
    def build(self, target=None, now=1_050_000_000):
        return build_clean_point_preview_request(
            target or selected_target(),
            now_monotonic_ns=now,
            minimum_score=0.7,
            maximum_position_std_m=0.10,
            maximum_age_ms=100.0,
        )

    def test_preview_flags_cannot_request_execution(self) -> None:
        payload = self.build()
        self.assertIs(payload["execute"], False)
        self.assertIs(payload["confirmed"], False)
        self.assertEqual(payload["plan"]["actions"][0]["action"], "clean_point")

    def test_candidate_stale_uncertain_and_non_map_targets_fail_closed(self) -> None:
        cases = (
            selected_target(status="candidate"),
            selected_target(frame="base_link"),
            selected_target(std=0.11),
        )
        for target in cases:
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    self.build(target)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.build(selected_target(), now=1_200_000_000)

    def test_existing_cleaner_ai_builds_only_0102_preview(self) -> None:
        try:
            from cleaner_ai.actions import CommandAgent
            from cleaner_ai.mcu import McuGateway
        except ImportError:
            self.skipTest("run from the integrated H:\\000s100p\\01 workspace")

        class NoSemantic:
            def infer(self, *_args, **_kwargs):
                raise AssertionError("structured preview must not call Qwen")

        payload = self.build()
        with tempfile.TemporaryDirectory() as directory:
            gateway = McuGateway(
                "jsonl",
                Path(directory) / "never-used.sock",
                Path(directory) / "commands.jsonl",
            )
            agent = CommandAgent(NoSemantic(), gateway, "unused")
            result = agent.process_structured(
                payload["plan"],
                request_id=payload["request_id"],
                source="vision_target_preview",
                execute=payload["execute"],
                confirmed=payload["confirmed"],
            )
            command = result["lower_controller_command"]
            self.assertEqual(command["protocol"], "cleaner.lower-command/1.0")
            self.assertEqual(command["actions"][0]["opcode"], "0x0102")
            self.assertIs(command["preview"], True)
            self.assertIsNone(result["dispatch"])
            self.assertFalse((Path(directory) / "commands.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

