from __future__ import annotations

import unittest

from cleaner_vision.hbn_frame_ipc import HbnNv12Frame, HbnNv12FrameHeader
from cleaner_vision.hbn_frame_pairing import HbnFrameTripletAssembler


CHANNELS = {
    "front_left": "j2100-a",
    "front": "j2100-b",
    "front_right": "j2100-c",
}


def frame(role, sequence, timestamp, *, source="vin_hardware", synchronized=False):
    header = HbnNv12FrameHeader.from_mapping({
        "protocol": "cleaner.hbn-nv12-frame/1.0",
        "role": role,
        "channel_id": CHANNELS[role],
        "sequence": sequence,
        "capture_monotonic_ns": timestamp,
        "timestamp_source": source,
        "hardware_synchronized": synchronized,
        "width": 4,
        "height": 2,
        "pixel_format": "NV12",
        "stride_y": 4,
        "stride_uv": 4,
        "payload_bytes": 12,
    })
    return HbnNv12Frame(header, bytes([16] * 8 + [128] * 4))


class HbnFrameTripletAssemblerTests(unittest.TestCase):
    def test_complete_triplet_is_emitted_in_role_order(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        output = gate.ingest([
            frame("front", 1, 1_003_000_000),
            frame("front_right", 1, 1_004_000_000),
            frame("front_left", 1, 1_000_000_000),
        ])
        self.assertEqual(len(output), 1)
        self.assertEqual(
            [item.header.role for item in output[0]],
            ["front_left", "front", "front_right"],
        )
        self.assertEqual(gate.report()["maximum_observed_skew_ms"], 4.0)

    def test_over_skew_drops_oldest_and_recovers_without_queueing(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        self.assertEqual(gate.ingest([
            frame("front_left", 1, 1_000_000_000),
            frame("front", 1, 1_010_000_000),
            frame("front_right", 1, 1_011_000_000),
        ]), ())
        output = gate.ingest([frame("front_left", 2, 1_012_000_000)])
        self.assertEqual(len(output), 1)
        self.assertEqual(gate.report()["skew_dropped"]["front_left"], 1)

    def test_newer_same_role_replaces_pending_frame(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        gate.ingest([
            frame("front", 1, 1_000_000_000),
            frame("front", 2, 1_001_000_000),
        ])
        self.assertEqual(gate.report()["replaced_pending"]["front"], 1)
        self.assertEqual(gate.report()["pending_roles"], ["front"])

    def test_source_reset_discards_partial_triplet_without_resetting_lineage(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        gate.ingest([
            frame("front_left", 1, 1_000_000_000),
            frame("front", 1, 1_001_000_000),
        ])
        gate.discard_pending_on_source_reset()
        report = gate.report()
        self.assertEqual(report["pending_roles"], [])
        self.assertEqual(report["source_reset_dropped"]["front_left"], 1)
        self.assertEqual(report["source_reset_dropped"]["front"], 1)
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            gate.ingest([frame("front", 1, 1_002_000_000)])
        output = gate.ingest([
            frame("front_left", 2, 1_010_000_000),
            frame("front", 2, 1_011_000_000),
            frame("front_right", 1, 1_012_000_000),
        ])
        self.assertEqual(len(output), 1)

    def test_batch_validation_is_atomic_for_bad_lineage(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            gate.ingest([
                frame("front_left", 2, 1_002_000_000),
                frame("front_left", 1, 1_001_000_000),
            ])
        self.assertEqual(gate.report()["received"]["front_left"], 0)
        self.assertEqual(gate.report()["pending_roles"], [])

    def test_host_timestamp_and_missing_hardware_sync_fail_closed(self) -> None:
        gate = HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=5.0)
        with self.assertRaisesRegex(ValueError, "VIN hardware"):
            gate.ingest([frame("front", 1, 1_000_000_000, source="host_monotonic")])
        strict = HbnFrameTripletAssembler(
            CHANNELS, maximum_skew_ms=5.0, require_hardware_synchronization=True
        )
        with self.assertRaisesRegex(ValueError, "hardware-synchronized"):
            strict.ingest([frame("front", 1, 1_000_000_000)])
        strict.ingest([frame("front", 1, 1_000_000_000, synchronized=True)])
        self.assertEqual(strict.report()["received"]["front"], 1)

    def test_invalid_mapping_and_skew_policy_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HbnFrameTripletAssembler({"front": "a"}, maximum_skew_ms=5.0)
        with self.assertRaises(ValueError):
            HbnFrameTripletAssembler(CHANNELS, maximum_skew_ms=20.1)


if __name__ == "__main__":
    unittest.main()
