from __future__ import annotations

import json
import struct
import unittest

from cleaner_vision.hbn_frame_ipc import (
    FRAME_PROTOCOL,
    HbnFrameDecoder,
    HbnFrameReceiver,
    HbnNv12Frame,
    HbnNv12FrameHeader,
    UnixHbnFrameSource,
    encode_frame,
)


class FakeReceiver:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def recv(self, maximum_bytes):
        if maximum_bytes <= 0:
            raise AssertionError("invalid maximum")
        return self.chunks.pop(0)

    def close(self):
        self.closed = True


def header(**changes):
    values = {
        "protocol": FRAME_PROTOCOL,
        "role": "front_left",
        "channel_id": "j2100-a",
        "sequence": 7,
        "capture_monotonic_ns": 123456789,
        "timestamp_source": "host_monotonic",
        "hardware_synchronized": False,
        "width": 4,
        "height": 2,
        "pixel_format": "NV12",
        "stride_y": 4,
        "stride_uv": 4,
        "payload_bytes": 12,
    }
    values.update(changes)
    return values


class HbnFrameIpcTests(unittest.TestCase):
    def test_chunked_and_concatenated_records_round_trip(self) -> None:
        first = HbnNv12Frame(HbnNv12FrameHeader.from_mapping(header()), bytes(range(12)))
        second_header = HbnNv12FrameHeader.from_mapping(
            header(role="front", channel_id="j2100-b", sequence=8)
        )
        second = HbnNv12Frame(second_header, b"x" * 12)
        wire = encode_frame(first) + encode_frame(second)
        decoder = HbnFrameDecoder()
        decoded = []
        for offset in range(0, len(wire), 3):
            decoded.extend(decoder.feed(wire[offset : offset + 3]))
        decoder.finish()
        self.assertEqual(decoded, [first, second])

    def test_unknown_fields_formats_and_sizes_fail_closed(self) -> None:
        invalid = (
            header(extra=True),
            header(role="roof"),
            header(pixel_format="RAW12"),
            header(width=3),
            header(stride_y=2),
            header(payload_bytes=11),
            header(hardware_synchronized=1),
            header(hardware_synchronized=True),
            header(timestamp_source="wall_clock"),
        )
        for mapping in invalid:
            with self.subTest(mapping=mapping):
                with self.assertRaises(ValueError):
                    HbnNv12FrameHeader.from_mapping(mapping)

    def test_rear_role_is_a_valid_four_camera_channel(self) -> None:
        value = HbnNv12FrameHeader.from_mapping(
            header(role="rear", channel_id="j2100-d")
        )
        self.assertEqual(value.role, "rear")

    def test_invalid_prefix_json_and_truncation_fail_closed(self) -> None:
        decoder = HbnFrameDecoder()
        with self.assertRaises(ValueError):
            decoder.feed(struct.pack(">I", 5000))
        decoder = HbnFrameDecoder()
        with self.assertRaises(ValueError):
            decoder.feed(struct.pack(">I", 1) + b"{")
        valid_header = json.dumps(header(), separators=(",", ":")).encode()
        decoder = HbnFrameDecoder()
        self.assertEqual(decoder.feed(struct.pack(">I", len(valid_header)) + valid_header), [])
        with self.assertRaises(ValueError):
            decoder.finish()

    def test_header_cannot_authorize_map_or_motion(self) -> None:
        with self.assertRaises(ValueError):
            HbnNv12FrameHeader.from_mapping(header(map_write_allowed=True))
        with self.assertRaises(ValueError):
            HbnNv12FrameHeader.from_mapping(header(motion_authorized=True))

    def test_stride_padding_is_removed_before_bgr_conversion(self) -> None:
        padded = HbnNv12FrameHeader.from_mapping(
            header(stride_y=6, stride_uv=6, payload_bytes=18)
        )
        y = bytes([16, 16, 16, 16, 99, 99] * 2)
        uv = bytes([128, 128, 128, 128, 77, 77])
        packet = HbnNv12Frame(padded, y + uv).to_bgr_packet()
        self.assertEqual(packet.frame.shape, (2, 4, 3))
        self.assertEqual(packet.role, "front_left")
        self.assertEqual(packet.sequence, 7)

    def test_receiver_enforces_per_role_monotonic_lineage(self) -> None:
        first = HbnNv12Frame(HbnNv12FrameHeader.from_mapping(header()), b"x" * 12)
        duplicate = HbnNv12Frame(
            HbnNv12FrameHeader.from_mapping(header(capture_monotonic_ns=123456790)),
            b"y" * 12,
        )
        transport = FakeReceiver([encode_frame(first), encode_frame(duplicate)])
        receiver = HbnFrameReceiver(transport)
        self.assertEqual(receiver.receive(), [first])
        with self.assertRaisesRegex(ValueError, "sequence"):
            receiver.receive()
        self.assertTrue(transport.closed)
        with self.assertRaises(RuntimeError):
            receiver.receive()

    def test_truncated_eof_closes_receiver(self) -> None:
        record = encode_frame(
            HbnNv12Frame(HbnNv12FrameHeader.from_mapping(header()), b"x" * 12)
        )
        transport = FakeReceiver([record[:-1], b""])
        receiver = HbnFrameReceiver(transport)
        self.assertEqual(receiver.receive(), [])
        with self.assertRaisesRegex(ValueError, "truncated"):
            receiver.receive()
        self.assertTrue(transport.closed)

    def test_unix_source_rejects_mcu_relative_and_invalid_timeout(self) -> None:
        with self.assertRaisesRegex(ValueError, "absolute"):
            UnixHbnFrameSource("relative.sock")
        with self.assertRaisesRegex(ValueError, "MCU"):
            UnixHbnFrameSource("/run/cleaner-mcu/command.sock")
        with self.assertRaisesRegex(ValueError, "timeout"):
            UnixHbnFrameSource("/run/cleaner-vision/hbn-frames.sock", timeout_s=0)


if __name__ == "__main__":
    unittest.main()
