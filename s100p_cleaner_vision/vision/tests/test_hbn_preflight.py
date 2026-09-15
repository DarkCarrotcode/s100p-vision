from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from cleaner_vision.hbn_camera_topology import HbnCameraTopology
from cleaner_vision.hbn_capture_manifest import (
    build_capture_manifest,
    main as manifest_main,
    write_capture_manifest,
)
from cleaner_vision.hbn_preflight import evaluate, main


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "exeed_hbn_topology_TEMPLATE_NOT_VALIDATED.json"
CATALOG = ROOT / "config" / "installed_camera_extra_modes_20260910.json"


def _ready_payload() -> dict:
    payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    bindings = (
        (0, "702000865AA", "front_left", "imx623std", 2,
         "LCE_GM24F100D12_S2T8E6R0", "RAW12"),
        (1, "704001945AA", "front", "isx031std", 12,
         "BLDCAS_M25F198D4P1A1_S2R0T8E5", "YUV422"),
        (2, "702000865AA", "front_right", "imx623std", 2,
         "LCE_GM24F100D12_S2T8E6R0", "RAW12"),
    )
    for index, part, role, plugin, mode, mode_name, native in bindings:
        port = payload["ports"][index]
        port.update({
            "connection_status": "connected_bound",
            "part_number": part,
            "assigned_role": role,
            "physical_mapping_evidence": "synthetic test fixture only",
            "serializer": "MAX96717F Rev6 DEV_ID 0xC8",
            "sensor_plugin": plugin,
            "extra_mode": mode,
            "mode_name": mode_name,
            "profile_evidence": "synthetic stable stream fixture only",
            "link_port": index,
            "virtual_channel": index,
            "native_input_format": native,
            "normalized_output_format": "NV12",
            "width": 1920,
            "height": 1536,
            "fps": 30,
            "qualification": {
                "electrical_link_verified": True,
                "physical_mapping_verified": True,
                "supplier_profile_verified": True,
                "stable_stream_verified": True,
            },
        })
    empty = payload["ports"][3]
    empty["connection_status"] = "empty"
    for key in (
        "part_number", "assigned_role", "physical_mapping_evidence", "serializer",
        "sensor_plugin", "extra_mode", "mode_name", "profile_evidence", "link_port",
        "virtual_channel", "native_input_format", "normalized_output_format", "width",
        "height", "fps",
    ):
        empty[key] = None
    empty["qualification"] = {
        "electrical_link_verified": False,
        "physical_mapping_verified": False,
        "supplier_profile_verified": False,
        "stable_stream_verified": False,
    }
    payload["synchronization"] = {
        "timestamp_source": "vin_hardware",
        "hardware_fsync_verified": False,
        "maximum_pairing_skew_ms": 5.0,
    }
    return payload


def _ready_four_payload() -> dict:
    payload = _ready_payload()
    port = payload["ports"][3]
    port.update({
        "connection_status": "connected_bound",
        "part_number": "704001942AA",
        "assigned_role": "rear",
        "physical_mapping_evidence": "synthetic four-camera fixture only",
        "serializer": "MAX96717F Rev6 DEV_ID 0xC8",
        "sensor_plugin": "isx031std",
        "extra_mode": 12,
        "mode_name": "BLDCAS_M25F198D4P1A1_S2R0T8E5",
        "profile_evidence": "synthetic stable stream fixture only",
        "link_port": 3,
        "virtual_channel": 3,
        "native_input_format": "YUV422",
        "normalized_output_format": "NV12",
        "width": 1920,
        "height": 1536,
        "fps": 30,
        "qualification": {
            "electrical_link_verified": True,
            "physical_mapping_verified": True,
            "supplier_profile_verified": True,
            "stable_stream_verified": True,
        },
    })
    return payload


class HbnPreflightTests(unittest.TestCase):
    def test_unvalidated_template_audits_without_claiming_capture_readiness(self) -> None:
        topology = HbnCameraTopology.from_files(TEMPLATE, CATALOG)
        report = evaluate(topology, check="audit")
        self.assertTrue(report["gate_passed"])
        self.assertFalse(report["three_camera_capture_ready"])
        self.assertFalse(report["live_camera_accessed"])
        self.assertFalse(report["motion_authorized"])

    def test_unvalidated_template_fails_capture_gate_with_actionable_reasons(self) -> None:
        topology = HbnCameraTopology.from_files(TEMPLATE, CATALOG)
        report = evaluate(topology, check="capture")
        self.assertFalse(report["gate_passed"])
        self.assertIn(
            "multi-camera capture requires VIN hardware timestamps", report["failures"]
        )
        self.assertIn("multi-camera pairing skew has not been measured", report["failures"])

    def test_probe_gate_requires_exact_port_and_rejects_link_only_port(self) -> None:
        topology = HbnCameraTopology.from_files(TEMPLATE, CATALOG)
        with self.assertRaisesRegex(ValueError, "requires one supported"):
            evaluate(topology, check="probe")
        report = evaluate(topology, check="probe", port_name="J2100_A")
        self.assertFalse(report["gate_passed"])

    def test_synthetic_complete_topology_passes_capture_gate(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "topology.json"
        path.write_text(json.dumps(_ready_payload()), encoding="utf-8")
        topology = HbnCameraTopology.from_files(path, CATALOG)
        report = evaluate(topology, check="capture")
        self.assertTrue(report["gate_passed"])
        self.assertEqual(report["failures"], [])

    def test_synthetic_four_camera_topology_and_manifest_include_rear(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "topology.json"
        path.write_text(json.dumps(_ready_four_payload()), encoding="utf-8")
        topology = HbnCameraTopology.from_files(path, CATALOG)
        report = evaluate(topology, check="capture")
        self.assertTrue(report["gate_passed"])
        self.assertTrue(report["four_camera_capture_ready"])
        manifest = build_capture_manifest(topology)
        self.assertEqual(len(manifest["channels"]), 4)
        self.assertEqual(manifest["channels"][-1]["role"], "rear")

    def test_duplicate_left_right_part_number_is_not_a_preflight_failure(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "topology.json"
        path.write_text(json.dumps(_ready_payload()), encoding="utf-8")
        report = evaluate(
            HbnCameraTopology.from_files(path, CATALOG), check="capture"
        )
        self.assertNotIn(
            "three unique part number bindings are required", report["failures"]
        )

    def test_cli_uses_exit_two_for_closed_gate_and_emits_json(self) -> None:
        code = main([
            "--topology", str(TEMPLATE),
            "--catalog", str(CATALOG),
            "--check", "capture",
        ])
        self.assertEqual(code, 2)

    def test_capture_manifest_refuses_unvalidated_topology_without_output(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        output = Path(directory.name) / "must-not-exist.json"
        code = manifest_main([
            "--topology", str(TEMPLATE),
            "--catalog", str(CATALOG),
            "--output", str(output),
        ])
        self.assertEqual(code, 2)
        self.assertFalse(output.exists())

    def test_capture_manifest_is_derived_from_qualified_topology(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "topology.json"
        path.write_text(json.dumps(_ready_payload()), encoding="utf-8")
        topology = HbnCameraTopology.from_files(path, CATALOG)
        manifest = build_capture_manifest(topology)
        self.assertEqual(manifest["schema"], "cleaner.hbn-capture-manifest/1.0")
        self.assertEqual(len(manifest["channels"]), 3)
        self.assertEqual(
            [channel["role"] for channel in manifest["channels"]],
            ["front_left", "front", "front_right"],
        )
        self.assertEqual(
            [channel["link_port"] for channel in manifest["channels"]],
            [0, 1, 2],
        )
        self.assertFalse(manifest["map_write_allowed"])
        self.assertFalse(manifest["motion_authorized"])

    @unittest.skipUnless(os.name == "posix", "POSIX mode bits are a board contract")
    def test_capture_manifest_is_0600_and_never_overwrites(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        topology_path = Path(directory.name) / "topology.json"
        topology_path.write_text(json.dumps(_ready_payload()), encoding="utf-8")
        topology = HbnCameraTopology.from_files(topology_path, CATALOG)
        payload = build_capture_manifest(topology)
        output = Path(directory.name) / "capture.json"
        write_capture_manifest(payload, output)
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        original = output.read_bytes()
        with self.assertRaises(FileExistsError):
            write_capture_manifest(payload, output)
        self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
