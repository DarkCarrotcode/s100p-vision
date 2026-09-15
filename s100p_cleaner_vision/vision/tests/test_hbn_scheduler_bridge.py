from __future__ import annotations

import unittest

from cleaner_vision.hbn_frame_ipc import HbnNv12Frame, HbnNv12FrameHeader
from cleaner_vision.hbn_scheduler_bridge import HbnSchedulerBridge
from cleaner_vision.multi_camera_scheduler import MultiCameraComputeScheduler


CHANNELS = {
    "front_left": "j2100-a",
    "front": "j2100-b",
    "front_right": "j2100-c",
}


def frame(role, channel, sequence, timestamp, *, synchronized=False):
    header = HbnNv12FrameHeader.from_mapping({
        "protocol": "cleaner.hbn-nv12-frame/1.0",
        "role": role,
        "channel_id": channel,
        "sequence": sequence,
        "capture_monotonic_ns": timestamp,
        "timestamp_source": "vin_hardware" if synchronized else "host_monotonic",
        "hardware_synchronized": synchronized,
        "width": 4,
        "height": 2,
        "pixel_format": "NV12",
        "stride_y": 4,
        "stride_uv": 4,
        "payload_bytes": 12,
    })
    return HbnNv12Frame(header, bytes([16] * 8 + [128] * 4))


class HbnSchedulerBridgeTests(unittest.TestCase):
    def test_mapping_requires_three_unique_physical_channels(self) -> None:
        with self.assertRaises(ValueError):
            HbnSchedulerBridge(MultiCameraComputeScheduler(), {"front": "j2100-a"})
        duplicate = dict(CHANNELS, front_right="j2100-a")
        with self.assertRaises(ValueError):
            HbnSchedulerBridge(MultiCameraComputeScheduler(), duplicate)

    def test_wrong_channel_rejects_entire_batch_before_submission(self) -> None:
        bridge = HbnSchedulerBridge(MultiCameraComputeScheduler(), CHANNELS)
        values = [
            frame("front_left", "j2100-a", 1, 1_000_000_000),
            frame("front", "j2100-d", 1, 1_000_000_001),
        ]
        with self.assertRaisesRegex(ValueError, "physically bound"):
            bridge.ingest(values)
        self.assertEqual(bridge.report()["received"], dict.fromkeys(CHANNELS, 0))
        self.assertEqual(bridge.report()["scheduler"]["latest_frame_slots"], [])

    def test_replaced_frame_is_never_converted_and_selected_frame_is_cached(self) -> None:
        bridge = HbnSchedulerBridge(MultiCameraComputeScheduler(), CHANNELS)
        old = frame("front", "j2100-b", 1, 1_000_000_000)
        new = frame("front", "j2100-b", 2, 1_001_000_000)
        bridge.ingest([old, new])
        first_decision, first_jobs = bridge.schedule(1_002_000_000)
        second_decision, second_jobs = bridge.schedule(1_003_000_000)
        self.assertEqual([job.model_role for job in first_jobs], ["obstacle", "search"])
        self.assertEqual(second_jobs, ())
        self.assertIs(first_jobs[0].image_bgr, first_jobs[1].image_bgr)
        self.assertTrue(all(job.frame.frame_seq == 2 for job in first_decision.jobs))
        self.assertEqual(second_decision.jobs, ())
        self.assertEqual(bridge.report()["bgr_materializations"]["front"], 1)
        self.assertEqual(bridge.report()["scheduler"]["statistics"]["replaced_pending"]["front"], 1)
        self.assertFalse(bridge.report()["motion_authorized"])

    def test_hardware_sync_policy_fails_closed(self) -> None:
        bridge = HbnSchedulerBridge(
            MultiCameraComputeScheduler(), CHANNELS, require_hardware_synchronization=True
        )
        with self.assertRaisesRegex(ValueError, "hardware-synchronized"):
            bridge.ingest([frame("front", "j2100-b", 1, 1_000_000_000)])
        bridge.ingest([
            frame("front", "j2100-b", 1, 1_000_000_000, synchronized=True)
        ])
        self.assertEqual(bridge.report()["received"]["front"], 1)


if __name__ == "__main__":
    unittest.main()
