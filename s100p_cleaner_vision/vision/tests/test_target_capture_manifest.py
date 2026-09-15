from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cleaner_vision.target_capture_manifest import (
    TARGET_CAPTURE_SCHEMA,
    TARGET_FINGERPRINT_SCHEMA,
    dataset_fingerprint,
    finalize_target_capture,
)
from cleaner_vision.v4l2_capture import FrameBundle, FramePacket, ThreeCameraDatasetRecorder
from test_v4l2_capture import capture_ready_rig


def completed_capture(directory: str, token_prefix: str = "fixture") -> Path:
    class Frame:
        shape = (720, 1280, 3)

        def __init__(self, token: str) -> None:
            self.token = token

    rig = capture_ready_rig(directory)
    output = Path(directory) / "capture"
    recorder = ThreeCameraDatasetRecorder(
        rig, output, jpeg_encoder=lambda frame, quality: f"jpeg:{frame.token}:{quality}".encode(),
    )
    partial = output.with_suffix(".partial")
    partial.mkdir()
    rig_bytes = rig.source_path.read_bytes()
    (partial / "rig_preset.json").write_bytes(rig_bytes)
    rows = []
    for bundle_index in range(2):
        packets = {
            role: FramePacket(
                role, rig.cameras[index].channel_id, bundle_index,
                1_000_000_000 + bundle_index * 50_000_000 + index,
                Frame(f"{token_prefix}:{bundle_index}:{role}"),
            )
            for index, role in enumerate(rig.desired_roles)
        }
        bundle = FrameBundle(
            bundle_index, packets,
            min(item.capture_monotonic_ns for item in packets.values()),
            max(item.capture_monotonic_ns for item in packets.values()),
            0.000002,
        )
        rows.append(recorder._write_bundle(partial, bundle))
    manifest = partial / "bundles.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8",
    )
    channels = []
    for channel in rig.cameras:
        channels.append({
            "role": channel.assigned_role,
            "channel_id": channel.channel_id,
            "part_number": channel.part_number,
            "capture_node": channel.capture_node,
            "native_stream": {
                "width": channel.native_stream.width,
                "height": channel.native_stream.height,
                "fps": channel.native_stream.fps,
                "pixel_format": channel.native_stream.pixel_format,
            },
        })
    report = {
        "schema": "cleaner.three-camera-capture/1.0",
        "status": "completed",
        "rig_id": rig.rig_id,
        "rig_preset_snapshot": {
            "path": "rig_preset.json", "bytes": len(rig_bytes),
            "sha256": hashlib.sha256(rig_bytes).hexdigest(),
        },
        "roles": list(rig.desired_roles),
        "channels": channels,
        "bundles": 2,
        "maximum_pairing_skew_ms": 10.0,
        "bundle_manifest": {
            "path": "bundles.jsonl", "records": 2, "bytes": manifest.stat().st_size,
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        },
        "capture_data_only": True,
        "intrinsics_qualified": False,
        "extrinsics_qualified": False,
        "localization_qualified": False,
        "map_write_allowed": False,
        "motion_authorized": False,
    }
    (partial / "capture_report.json").write_text(json.dumps(report), encoding="utf-8")
    partial.replace(output)
    return output


class TargetCaptureManifestTests(unittest.TestCase):
    def test_finalizes_all_three_roles_as_one_unassigned_capture_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            capture = completed_capture(directory)
            payload = finalize_target_capture(
                capture, session="2026-09-09-am", route="plaza-a", conditions=["day", "dry"],
            )
            self.assertEqual(payload["schema"], TARGET_CAPTURE_SCHEMA)
            self.assertEqual(payload["dataset_fingerprint_schema"], TARGET_FINGERPRINT_SCHEMA)
            self.assertEqual(payload["dataset_fingerprint_sha256"], dataset_fingerprint(payload["frames"]))
            self.assertEqual(len(payload["frames"]), 6)
            self.assertEqual(len({row["capture_group"] for row in payload["frames"]}), 1)
            self.assertEqual(
                {row["physical_camera_role"] for row in payload["frames"]},
                {"front_left", "front", "front_right"},
            )
            self.assertTrue(all(row["split"] == "unassigned" for row in payload["frames"]))
            self.assertTrue((capture / "dataset_manifest.json").is_file())
            self.assertTrue((capture / "frames.jsonl").is_file())

    def test_refuses_overwrite_and_tampered_image_without_partial_publication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            capture = completed_capture(directory)
            bundle = json.loads((capture / "bundles.jsonl").read_text().splitlines()[0])
            image = capture / bundle["frames"]["front"]["image"]
            image.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash or byte count"):
                finalize_target_capture(capture, session="s", route="r", conditions=["day"])
            self.assertFalse((capture / "dataset_manifest.json").exists())
            self.assertFalse((capture / "frames.jsonl").exists())

    def test_completed_manifest_is_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            capture = completed_capture(directory)
            finalize_target_capture(capture, session="s", route="r", conditions=["day"])
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                finalize_target_capture(capture, session="s", route="r", conditions=["day"])


if __name__ == "__main__":
    unittest.main()
