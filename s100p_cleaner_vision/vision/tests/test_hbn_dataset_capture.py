from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cleaner_vision.hbn_camera_topology import HbnCameraTopology
from cleaner_vision.hbn_dataset_capture import (
    FrameQualityPolicy,
    HbnThreeCameraDatasetRecorder,
    assess_frame_quality,
    main,
)
from cleaner_vision.hbn_frame_ipc import HbnNv12Frame, HbnNv12FrameHeader
from cleaner_vision.target_capture_manifest import finalize_target_capture

try:
    from tools.merge_vehicle_captures import merge_capture_manifests
except ImportError:
    merge_capture_manifests = None


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "exeed_hbn_topology_TEMPLATE_NOT_VALIDATED.json"
CATALOG = ROOT / "config" / "installed_camera_extra_modes_20260910.json"
ROLES = ("front_left", "front", "front_right")


def ready_topology(directory: Path) -> HbnCameraTopology:
    payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    parts = ("702000865AA", "704001945AA", "704001942AA")
    modes = (
        ("imx623std", 2, "LCE_GM24F100D12_S2T8E6R0", "RAW12"),
        ("isx031std", 12, "BLDCAS_M25F198D4P1A1_S2R0T8E5", "YUV422"),
        ("imx623std", 2, "LCE_GM24F100D12_S2T8E6R0", "RAW12"),
    )
    for index, (role, part, mode) in enumerate(zip(ROLES, parts, modes)):
        plugin, extra, name, native = mode
        payload["ports"][index] = {
            "port": f"J2100_{'ABCD'[index]}",
            "connection_status": "connected_bound",
            "part_number": part,
            "assigned_role": role,
            "physical_mapping_evidence": "synthetic unit-test receipt",
            "serializer": "MAX96717F Rev6 DEV_ID 0xC8",
            "sensor_plugin": plugin,
            "extra_mode": extra,
            "mode_name": name,
            "profile_evidence": "synthetic stable-stream unit-test receipt",
            "link_port": index,
            "virtual_channel": index,
            "native_input_format": native,
            "normalized_output_format": "NV12",
            "width": 16,
            "height": 16,
            "fps": 30,
            "qualification": {
                "electrical_link_verified": True,
                "physical_mapping_verified": True,
                "supplier_profile_verified": True,
                "stable_stream_verified": True,
            },
        }
    payload["ports"][3] = {
        "port": "J2100_D",
        "connection_status": "empty",
        "part_number": None,
        "assigned_role": None,
        "physical_mapping_evidence": None,
        "serializer": None,
        "sensor_plugin": None,
        "extra_mode": None,
        "mode_name": None,
        "profile_evidence": None,
        "link_port": None,
        "virtual_channel": None,
        "native_input_format": None,
        "normalized_output_format": None,
        "width": None,
        "height": None,
        "fps": None,
        "qualification": {
            "electrical_link_verified": False,
            "physical_mapping_verified": False,
            "supplier_profile_verified": False,
            "stable_stream_verified": False,
        },
    }
    payload["synchronization"] = {
        "timestamp_source": "vin_hardware",
        "hardware_fsync_verified": False,
        "maximum_pairing_skew_ms": 5.0,
    }
    path = directory / "topology.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return HbnCameraTopology.from_files(path, CATALOG)


def nv12_frame(role: str, sequence: int, timestamp_ns: int, variant: int) -> HbnNv12Frame:
    width = height = 16
    yy, xx = np.indices((height, width))
    role_offset = ROLES.index(role) * 17
    y = (((xx + yy + variant + role_offset) % 2) * 150 + 50).astype(np.uint8)
    # Add a role- and sequence-specific patch so JPEG content is unique.
    y[:4, :4] = np.uint8(30 + role_offset + variant * 3)
    uv = np.full((height // 2, width), 128, dtype=np.uint8)
    payload = y.tobytes() + uv.tobytes()
    header = HbnNv12FrameHeader.from_mapping({
        "protocol": "cleaner.hbn-nv12-frame/1.0",
        "role": role,
        "channel_id": f"j2100-{'abc'[ROLES.index(role)]}",
        "sequence": sequence,
        "capture_monotonic_ns": timestamp_ns,
        "timestamp_source": "vin_hardware",
        "hardware_synchronized": False,
        "width": width,
        "height": height,
        "pixel_format": "NV12",
        "stride_y": width,
        "stride_uv": width,
        "payload_bytes": len(payload),
    })
    return HbnNv12Frame(header, payload)


def triplet(sequence: int, base_timestamp_ns: int, variant: int) -> list[HbnNv12Frame]:
    return [
        nv12_frame(role, sequence, base_timestamp_ns + index * 1_000_000, variant)
        for index, role in enumerate(ROLES)
    ]


def decode_test_nv12(frame: HbnNv12Frame) -> np.ndarray:
    header = frame.header
    y_bytes = header.stride_y * header.height
    y = np.frombuffer(frame.payload[:y_bytes], dtype=np.uint8).reshape(
        header.height, header.stride_y
    )[:, :header.width]
    return np.repeat(y[:, :, None], 3, axis=2)


def encode_test_jpeg(frame: np.ndarray, _quality: int) -> bytes:
    # The capture contract is about atomicity, hashes and provenance. Actual
    # JPEG coding remains covered by the board's OpenCV-backed path.
    return b"synthetic-jpeg\0" + frame.tobytes()


class FakeSource:
    def __init__(self, batches):
        self.batches = list(batches)
        self.connected = False
        self.closed = False

    def connect(self):
        self.connected = True

    def receive(self):
        if not self.connected or self.closed:
            raise RuntimeError("fake source is not connected")
        if not self.batches:
            raise EOFError("synthetic end")
        return self.batches.pop(0)

    def close(self):
        self.closed = True


class IncrementingClock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        self.value += 1_000_000
        return self.value


class HbnDatasetCaptureTests(unittest.TestCase):
    def test_dataset_capture_explicitly_rejects_mcu_command_socket(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            topology = ready_topology(directory)
            with self.assertRaisesRegex(ValueError, "MCU command socket"):
                HbnThreeCameraDatasetRecorder(
                    topology,
                    "/run/cleaner-mcu/command.sock",
                    directory / "must-not-exist",
                    source_factory=lambda: FakeSource([]),
                    frame_decoder=decode_test_nv12,
                    jpeg_encoder=encode_test_jpeg,
                )
            self.assertFalse((directory / "must-not-exist").exists())

    def test_quality_gate_detects_dark_blur_and_near_duplicate(self) -> None:
        policy = FrameQualityPolicy(
            minimum_laplacian_variance=1.0,
            minimum_duplicate_mad=0.5,
        )
        checker = np.indices((32, 32)).sum(axis=0).astype(np.uint8) % 2 * 200 + 25
        checker = checker.astype(np.uint8)
        accepted = assess_frame_quality(checker, policy)
        self.assertTrue(accepted.accepted)
        duplicate = assess_frame_quality(
            checker.copy(), policy, previous_thumbnail=accepted.thumbnail
        )
        self.assertIn("near_duplicate", duplicate.reasons)
        black = assess_frame_quality(np.zeros((32, 32), dtype=np.uint8), policy)
        self.assertIn("blur", black.reasons)
        self.assertIn("underexposed_mean", black.reasons)
        self.assertIn("underexposed_clipping", black.reasons)

    def test_hbn_capture_is_triplet_atomic_hash_bound_and_finalizable(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            topology = ready_topology(directory)
            source = FakeSource([
                triplet(0, 1_000_000_000, 1),
                triplet(1, 1_600_000_000, 2),
            ])
            output = directory / "capture"
            recorder = HbnThreeCameraDatasetRecorder(
                topology,
                "/run/cleaner-vision/hbn.sock",
                output,
                source_factory=lambda: source,
                frame_decoder=decode_test_nv12,
                jpeg_encoder=encode_test_jpeg,
                quality_policy=FrameQualityPolicy(
                    minimum_laplacian_variance=1.0,
                    minimum_duplicate_mad=0.1,
                ),
                clock_ns=IncrementingClock(),
                sampling_hz=2.0,
            )
            report = recorder.run(maximum_bundles=2, maximum_duration_s=5.0)
            self.assertEqual(report["bundles"], 2)
            self.assertEqual(report["timestamp_source"], "vin_hardware")
            self.assertFalse(report["map_write_allowed"])
            self.assertFalse(report["motion_authorized"])
            self.assertEqual(len(list((output / "frames").rglob("*.jpg"))), 6)
            rows = [
                json.loads(line)
                for line in (output / "bundles.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["bundle_sequence"] for row in rows], [0, 1])
            self.assertTrue(all(row["quality"]["triplet_accepted"] for row in rows))
            finalized = finalize_target_capture(
                output,
                session="synthetic_hbn",
                route="flat_square",
                conditions=["synthetic", "day"],
            )
            self.assertEqual(len(finalized["frames"]), 6)
            self.assertEqual(finalized["split_policy"]["name"], "unassigned")
            self.assertTrue(any(
                "VIN hardware timestamps" in warning
                for warning in finalized["warnings"]
            ))

    @unittest.skipIf(
        merge_capture_manifests is None,
        "standalone package does not include the board dataset tools directory",
    )
    def test_two_hbn_routes_finalize_and_merge_without_losing_camera_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            manifests = []
            source_bytes = 0
            for index in range(2):
                route_root = directory / f"source-{index}"
                route_root.mkdir()
                topology = ready_topology(route_root)
                output = route_root / "capture"
                recorder = HbnThreeCameraDatasetRecorder(
                    topology,
                    "/run/cleaner-vision/hbn.sock",
                    output,
                    source_factory=lambda index=index: FakeSource([
                        triplet(0, 1_000_000_000, index + 1),
                    ]),
                    frame_decoder=decode_test_nv12,
                    jpeg_encoder=encode_test_jpeg,
                    quality_policy=FrameQualityPolicy(
                        minimum_laplacian_variance=1.0,
                        minimum_duplicate_mad=0.1,
                    ),
                    clock_ns=IncrementingClock(),
                    sampling_hz=2.0,
                )
                recorder.run(maximum_bundles=1, maximum_duration_s=5.0)
                finalized = finalize_target_capture(
                    output,
                    session=f"session-{index}",
                    route=f"route-{index}",
                    conditions=["day", "dry"],
                )
                self.assertEqual(
                    {frame["physical_camera_role"] for frame in finalized["frames"]},
                    set(ROLES),
                )
                source_bytes += sum(
                    (output / frame["image"]).stat().st_size
                    for frame in finalized["frames"]
                )
                manifests.append(output / "dataset_manifest.json")

            merged_root = directory / "merged"
            merged = merge_capture_manifests(
                manifests, merged_root, minimum_free_bytes=0,
            )
            self.assertEqual(len(merged["source_manifests"]), 2)
            self.assertEqual(len(merged["videos"]), 2)
            self.assertEqual(len(merged["frames"]), 6)
            self.assertEqual(
                {frame["physical_camera_role"] for frame in merged["frames"]},
                set(ROLES),
            )
            self.assertEqual(
                merged["storage_preflight"]["source_frame_bytes"], source_bytes,
            )
            self.assertTrue(all(
                (merged_root / frame["image"]).is_file()
                for frame in merged["frames"]
            ))

    def test_one_bad_camera_rejects_the_whole_triplet(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            topology = ready_topology(directory)
            bad = triplet(0, 1_000_000_000, 1)
            original = bad[1]
            dark_payload = bytes(original.header.payload_bytes)
            bad[1] = HbnNv12Frame(original.header, dark_payload)
            source = FakeSource([bad, triplet(1, 1_600_000_000, 2)])
            output = directory / "capture"
            recorder = HbnThreeCameraDatasetRecorder(
                topology,
                "/run/cleaner-vision/hbn.sock",
                output,
                source_factory=lambda: source,
                frame_decoder=decode_test_nv12,
                jpeg_encoder=encode_test_jpeg,
                quality_policy=FrameQualityPolicy(
                    minimum_laplacian_variance=1.0,
                    minimum_duplicate_mad=0.1,
                ),
                clock_ns=IncrementingClock(),
                sampling_hz=2.0,
            )
            report = recorder.run(maximum_bundles=1, maximum_duration_s=5.0)
            self.assertEqual(report["bundles"], 1)
            self.assertEqual(report["rejected_triplets"], 1)
            self.assertIn("blur", report["quality_rejections"]["front"])
            self.assertEqual(len(list((output / "frames").rglob("*.jpg"))), 3)
            row = json.loads((output / "bundles.jsonl").read_text().strip())
            self.assertEqual(row["bundle_sequence"], 0)
            self.assertEqual(
                {frame["camera_sequence"] for frame in row["frames"].values()},
                {1},
            )

    def test_unvalidated_template_refuses_before_socket_or_output_access(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            output = Path(directory_name) / "must-not-exist"
            result = main([
                "--topology", str(TEMPLATE),
                "--catalog", str(CATALOG),
                "--socket", "/run/cleaner-vision/missing.sock",
                "--output", str(output),
                "--duration-s", "0.01",
            ])
            self.assertEqual(result, 2)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".partial").exists())

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None,
        "OpenCV is exercised on the S100P candidate environment",
    )
    def test_default_nv12_decode_and_jpeg_encode_path(self) -> None:
        frame = nv12_frame("front", 7, 1_000_000_000, 3)
        bgr = frame.to_bgr_packet().frame
        self.assertEqual(bgr.shape, (16, 16, 3))
        from cleaner_vision.v4l2_capture import _encode_jpeg

        encoded = _encode_jpeg(bgr, 95)
        self.assertTrue(encoded.startswith(b"\xff\xd8"))
        self.assertTrue(encoded.endswith(b"\xff\xd9"))


if __name__ == "__main__":
    unittest.main()
