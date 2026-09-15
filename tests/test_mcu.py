import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from sanitation_vision.mcu import (
    ACK_FRAME_SIZE,
    FRAME_SIZE,
    decode_ack,
    decode_frame,
    encode_ack,
    encode_command,
    encode_preempt_stop,
    export_plan,
    validate_ack_log,
)


class McuProtocolTests(unittest.TestCase):
    @staticmethod
    def cleaning_plan():
        return {
            "protocol_version": "sanitation-mcu/1",
            "plan_id": "0123456789abcdef",
            "commands": [
                {"id": 0, "action": "set_cleaner", "enabled": True, "requires_ack": True},
                {"id": 1, "action": "drive", "distance_m": 1.0, "speed_mps": 0.4, "cleaning": True, "requires_ack": True},
                {"id": 2, "action": "target_reached", "target_id": 7, "requires_ack": False, "commit_eligible": True, "ack_after_command_id": 1, "ack_after_action": "drive"},
                {"id": 3, "action": "set_cleaner", "enabled": False, "requires_ack": True},
                {"id": 4, "action": "stop", "requires_ack": True},
            ],
        }

    def test_round_trip_and_crc(self):
        command = {
            "id": 7, "action": "drive", "requires_ack": True,
            "timeout_s": 2.5, "distance_m": 1.25, "speed_mps": 0.45,
            "cleaning": True,
        }
        encoded = encode_command("0123456789abcdef", command)
        self.assertEqual(len(encoded), FRAME_SIZE)
        decoded = decode_frame(encoded)
        self.assertEqual(decoded.command_id, 7)
        self.assertEqual(decoded.action, "drive")
        self.assertTrue(decoded.requires_ack)
        self.assertTrue(decoded.cleaning)
        self.assertFalse(decoded.preempt)
        self.assertAlmostEqual(decoded.value0, 1.25)
        self.assertAlmostEqual(decoded.value1, 0.45, places=5)
        damaged = bytearray(encoded)
        damaged[10] ^= 0xFF
        with self.assertRaisesRegex(ValueError, "CRC32"):
            decode_frame(bytes(damaged))

    def test_export_skips_software_checkpoint(self):
        plan = {
            "protocol_version": "sanitation-mcu/1", "plan_id": "0123456789abcdef",
            "commands": [
                {"id": 0, "action": "set_cleaner", "enabled": True, "requires_ack": True, "timeout_s": 2},
                {"id": 1, "action": "target_reached", "requires_ack": False, "timeout_s": 0},
                {"id": 2, "action": "stop", "requires_ack": True, "timeout_s": 2},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.bin"
            manifest = export_plan(plan, path)
            self.assertEqual(path.stat().st_size, FRAME_SIZE * 2)
            self.assertEqual(manifest["hardware_frame_count"], 2)
            self.assertEqual(manifest["software_checkpoint_count"], 1)

    def test_preempt_stop_is_out_of_band_and_keeps_wire_size(self):
        encoded = encode_preempt_stop("0123456789abcdef", command_id=99)
        self.assertEqual(len(encoded), FRAME_SIZE)
        decoded = decode_frame(encoded)
        self.assertEqual(decoded.action, "stop")
        self.assertTrue(decoded.preempt)
        self.assertTrue(decoded.requires_ack)
        self.assertEqual(decoded.command_id, 99)

    def test_only_stop_can_preempt(self):
        with self.assertRaisesRegex(ValueError, "Only stop"):
            encode_command("0123456789abcdef", {
                "id": 1, "action": "drive", "distance_m": 1,
                "speed_mps": 1, "preempt": True,
            })

    def test_decoder_rejects_forged_non_stop_preempt(self):
        encoded = bytearray(encode_command("0123456789abcdef", {
            "id": 1, "action": "drive", "distance_m": 1, "speed_mps": 1,
        }))
        flags = struct.unpack_from("<I", encoded, 16)[0] | (1 << 2)
        struct.pack_into("<I", encoded, 16, flags)
        struct.pack_into("<I", encoded, 36, zlib.crc32(encoded[:36]) & 0xFFFFFFFF)
        with self.assertRaisesRegex(ValueError, "Only stop"):
            decode_frame(bytes(encoded))

    def test_command_and_decoder_reject_illegal_or_reserved_flags(self):
        with self.assertRaisesRegex(ValueError, "Only drive"):
            encode_command("0123456789abcdef", {
                "id": 1, "action": "turn", "angle_deg": 10,
                "angular_speed_deg_s": 5, "cleaning": True,
            })
        encoded = bytearray(encode_command("0123456789abcdef", {
            "id": 1, "action": "stop", "requires_ack": True,
        }))
        flags = struct.unpack_from("<I", encoded, 16)[0] | (1 << 7)
        struct.pack_into("<I", encoded, 16, flags)
        struct.pack_into("<I", encoded, 36, zlib.crc32(encoded[:36]) & 0xFFFFFFFF)
        with self.assertRaisesRegex(ValueError, "unknown flag"):
            decode_frame(bytes(encoded))

    def test_ack_round_trip_uses_distinct_magic_and_crc(self):
        encoded = encode_ack("0123456789abcdef", 8, "drive", cleaning=True)
        self.assertEqual(len(encoded), ACK_FRAME_SIZE)
        ack = decode_ack(encoded)
        self.assertEqual(ack.command_id, 8)
        self.assertEqual(ack.status, "completed")
        self.assertTrue(ack.cleaning)
        damaged = bytearray(encoded)
        damaged[10] ^= 0x20
        with self.assertRaisesRegex(ValueError, "ACK CRC32"):
            decode_ack(bytes(damaged))

    def test_python_codec_matches_firmware_golden_vectors(self):
        vectors = json.loads(
            (Path(__file__).resolve().parents[1] / "firmware" / "protocol_test_vectors.json")
            .read_text(encoding="utf-8")
        )["vectors"]
        self.assertEqual(
            encode_command("0123456789abcdef", {
                "id": 7, "action": "drive", "requires_ack": True,
                "timeout_s": 2.5, "distance_m": 1.25,
                "speed_mps": 0.45, "cleaning": True,
            }).hex(),
            vectors["drive_cleaning_command"]["wire_hex"],
        )
        self.assertEqual(
            encode_ack("0123456789abcdef", 7, "drive", cleaning=True).hex(),
            vectors["drive_completed_ack"]["wire_hex"],
        )
        self.assertEqual(
            encode_ack(
                "0123456789abcdef", 9, "stop",
                status="failed", error_code=12,
            ).hex(),
            vectors["failed_stop_ack"]["wire_hex"],
        )
        self.assertEqual(
            encode_preempt_stop("0123456789abcdef", 0xFFFFFFFF).hex(),
            vectors["preempt_stop_command"]["wire_hex"],
        )
        self.assertEqual(
            encode_ack(
                "0123456789abcdef", 0xFFFFFFFF, "stop", preempt=True,
            ).hex(),
            vectors["preempt_completed_ack"]["wire_hex"],
        )

    def test_ordered_ack_log_authorizes_target_only_after_cleaning_drive(self):
        plan = self.cleaning_plan()
        payload = b"".join([
            encode_ack(plan["plan_id"], 0, "set_cleaner"),
            encode_ack(plan["plan_id"], 1, "drive", cleaning=True),
        ])
        acknowledgements, targets = validate_ack_log(plan, payload)
        self.assertEqual([ack.command_id for ack in acknowledgements], [0, 1])
        self.assertEqual(targets, [7])

    def test_ack_log_rejects_out_of_order_or_failed_command(self):
        plan = self.cleaning_plan()
        with self.assertRaisesRegex(ValueError, "out of order"):
            validate_ack_log(
                plan, encode_ack(plan["plan_id"], 1, "drive", cleaning=True)
            )
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            validate_ack_log(
                plan,
                encode_ack(
                    plan["plan_id"], 0, "set_cleaner",
                    status="failed", error_code=3,
                ),
            )

    def test_ack_log_rejects_checkpoint_not_bound_to_cleaning_drive(self):
        plan = self.cleaning_plan()
        plan["commands"][2]["ack_after_command_id"] = 0
        with self.assertRaisesRegex(ValueError, "not bound to a cleaning drive"):
            validate_ack_log(
                plan, encode_ack(plan["plan_id"], 0, "set_cleaner")
            )


if __name__ == "__main__":
    unittest.main()
