from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cleaner_vision.camera_rig import CameraRigPreset
from cleaner_vision.v4l2_capture import (
    FrameBundle,
    FramePacket,
    SynchronizedFrameBundler,
    ThreeCameraDatasetRecorder,
)


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "exeed_three_camera_rig_TEMPLATE_NOT_VALIDATED.json"


def capture_ready_rig(directory: str) -> CameraRigPreset:
    payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    roles = ("front_left", "front", "front_right")
    for index, (camera, role) in enumerate(zip(payload["cameras"], roles)):
        camera["assigned_role"] = role
        camera["assignment_status"] = "physically_verified"
        camera["assignment_evidence"] = f"fixture physical verification {role}"
        camera["transport"] = "fixture-transport"
        camera["capture_backend"] = "opencv-v4l2"
        camera["capture_node"] = f"/dev/video{index}"
        camera["native_stream"] = {
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "pixel_format": "MJPG",
        }
        camera["qualification"]["electrical_link_verified"] = True
        camera["qualification"]["stream_verified"] = True
    payload["synchronization"] = {
        "timestamp_source": "capture_monotonic_ns",
        "maximum_pairing_skew_ms": 10.0,
    }
    path = Path(directory) / "capture_rig.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return CameraRigPreset.from_file(path)


class V4L2CaptureTests(unittest.TestCase):
    def test_capture_gate_is_separate_from_map_runtime_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rig = capture_ready_rig(directory)
            self.assertTrue(rig.capture_ready)
            self.assertFalse(rig.runtime_ready)
            rig.require_capture_ready()
            with self.assertRaisesRegex(RuntimeError, "not runtime-qualified"):
                rig.require_runtime_ready()

    def test_unresolved_operator_template_cannot_start_capture(self) -> None:
        rig = CameraRigPreset.from_file(TEMPLATE)
        self.assertFalse(rig.capture_ready)
        with self.assertRaisesRegex(RuntimeError, "not capture-qualified"):
            rig.require_capture_ready()

    def test_capture_node_must_be_an_absolute_device_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
            roles = ("front_left", "front", "front_right")
            for index, (camera, role) in enumerate(zip(payload["cameras"], roles)):
                camera["assigned_role"] = role
                camera["assignment_status"] = "physically_verified"
                camera["assignment_evidence"] = "fixture"
                camera["transport"] = "fixture-transport"
                camera["capture_backend"] = "opencv-v4l2"
                camera["capture_node"] = f"relative/video{index}"
                camera["native_stream"] = {
                    "width": 1280, "height": 720, "fps": 30.0, "pixel_format": "MJPG",
                }
                camera["qualification"]["electrical_link_verified"] = True
                camera["qualification"]["stream_verified"] = True
            payload["synchronization"] = {
                "timestamp_source": "capture_monotonic_ns",
                "maximum_pairing_skew_ms": 10.0,
            }
            path = Path(directory) / "relative_node_rig.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(CameraRigPreset.from_file(path).capture_ready)

    def test_pairs_three_roles_and_drops_only_old_skewed_head(self) -> None:
        bundler = SynchronizedFrameBundler(
            ("front_left", "front", "front_right"), maximum_pairing_skew_ms=5.0
        )
        bundler.push(FramePacket("front_left", "left", 0, 1_000_000, object()))
        bundler.push(FramePacket("front_left", "left", 1, 10_000_000, object()))
        bundler.push(FramePacket("front", "front", 0, 10_500_000, object()))
        bundler.push(FramePacket("front_right", "right", 0, 11_000_000, object()))
        bundle = bundler.pop_ready()
        self.assertIsNotNone(bundle)
        assert bundle is not None
        self.assertEqual(bundle.sequence, 0)
        self.assertEqual(
            {role: packet.sequence for role, packet in bundle.frames.items()},
            {"front_left": 1, "front": 0, "front_right": 0},
        )
        self.assertEqual(bundle.pairing_skew_ms, 1.0)
        self.assertEqual(bundler.dropped_skew["front_left"], 1)
        self.assertEqual(sum(bundler.dropped_skew.values()), 1)

    def test_nonmonotonic_or_unknown_frames_fail_closed(self) -> None:
        bundler = SynchronizedFrameBundler(
            ("front_left", "front", "front_right"), maximum_pairing_skew_ms=5.0
        )
        bundler.push(FramePacket("front", "front", 0, 10, object()))
        with self.assertRaisesRegex(ValueError, "sequence"):
            bundler.push(FramePacket("front", "front", 0, 11, object()))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            bundler.push(FramePacket("front", "front", 1, 9, object()))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            bundler.push(FramePacket("rear", "rear", 0, 10, object()))

    def test_bounded_queue_counts_overflow(self) -> None:
        bundler = SynchronizedFrameBundler(
            ("front_left", "front", "front_right"),
            maximum_pairing_skew_ms=5.0,
            queue_capacity=1,
        )
        bundler.push(FramePacket("front", "front", 0, 10, object()))
        bundler.push(FramePacket("front", "front", 1, 20, object()))
        self.assertEqual(bundler.dropped_overflow["front"], 1)

    def test_bundle_images_and_manifest_rows_are_hash_bound_and_non_operational(self) -> None:
        class Frame:
            shape = (720, 1280, 3)

        with tempfile.TemporaryDirectory() as directory:
            rig = capture_ready_rig(directory)
            recorder = ThreeCameraDatasetRecorder(
                rig,
                Path(directory) / "capture",
                jpeg_encoder=lambda frame, quality: f"jpeg:{id(frame)}:{quality}".encode(),
            )
            packets = {
                role: FramePacket(role, f"channel-{role}", index, 1_000_000 + index, Frame())
                for index, role in enumerate(rig.desired_roles)
            }
            bundle = FrameBundle(7, packets, 1_000_000, 1_000_002, 0.000002)
            root = Path(directory) / "partial"
            row = recorder._write_bundle(root, bundle)
            self.assertEqual(row["bundle_sequence"], 7)
            self.assertFalse(row["localization_qualified"])
            self.assertFalse(row["map_write_allowed"])
            self.assertFalse(row["motion_authorized"])
            for role in rig.desired_roles:
                image = root / row["frames"][role]["image"]
                self.assertTrue(image.is_file())
                self.assertEqual(
                    hashlib.sha256(image.read_bytes()).hexdigest(),
                    row["frames"][role]["sha256"],
                )

    def test_failed_bundle_write_removes_images_and_temporary_files(self) -> None:
        class Frame:
            shape = (720, 1280, 3)

        with tempfile.TemporaryDirectory() as directory:
            rig = capture_ready_rig(directory)
            calls = 0

            def encoder(_frame: object, _quality: int) -> bytes:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("fixture encode failure")
                return b"jpeg"

            recorder = ThreeCameraDatasetRecorder(
                rig, Path(directory) / "capture", jpeg_encoder=encoder,
            )
            packets = {
                role: FramePacket(role, f"channel-{role}", index, 1_000_000 + index, Frame())
                for index, role in enumerate(rig.desired_roles)
            }
            bundle = FrameBundle(0, packets, 1_000_000, 1_000_002, 0.000002)
            root = Path(directory) / "partial"
            with self.assertRaisesRegex(RuntimeError, "fixture encode failure"):
                recorder._write_bundle(root, bundle)
            self.assertEqual(list(root.rglob("*.jpg")), [])
            self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_completed_capture_binds_rig_and_manifest_hashes(self) -> None:
        class Frame:
            shape = (720, 1280, 3)

        class Device:
            def read(self) -> tuple[bool, Frame]:
                return True, Frame()

            def release(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as directory:
            rig = capture_ready_rig(directory)
            output = Path(directory) / "capture"
            recorder = ThreeCameraDatasetRecorder(
                rig,
                output,
                capture_factory=lambda _channel: Device(),
                jpeg_encoder=lambda _frame, _quality: b"fixture-jpeg",
                queue_capacity=32,
            )
            report = recorder.run(maximum_bundles=1, maximum_duration_s=2.0)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["bundles"], 1)
            self.assertEqual(report["bundle_manifest"]["records"], 1)
            manifest = output / report["bundle_manifest"]["path"]
            rig_snapshot = output / report["rig_preset_snapshot"]["path"]
            self.assertEqual(
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
                report["bundle_manifest"]["sha256"],
            )
            self.assertEqual(
                hashlib.sha256(rig_snapshot.read_bytes()).hexdigest(),
                report["rig_preset_snapshot"]["sha256"],
            )
            self.assertEqual(rig_snapshot.read_bytes(), rig.source_path.read_bytes())
            self.assertFalse(report["localization_qualified"])
            self.assertFalse(report["map_write_allowed"])
            self.assertFalse(report["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
