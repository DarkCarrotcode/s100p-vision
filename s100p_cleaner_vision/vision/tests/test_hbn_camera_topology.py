from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cleaner_vision.hbn_camera_topology import HbnCameraTopology


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "exeed_hbn_topology_TEMPLATE_NOT_VALIDATED.json"
CATALOG = ROOT / "config" / "installed_camera_extra_modes_20260910.json"


def load_template():
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def bind_camera(port, *, part, role, plugin, mode, mode_name, link, native):
    port.update({
        "connection_status": "connected_bound",
        "part_number": part,
        "assigned_role": role,
        "physical_mapping_evidence": f"operator receipt binds {port['port']} to {part} as {role}",
        "serializer": "MAX96717F Rev6 DEV_ID 0xC8",
        "sensor_plugin": plugin,
        "extra_mode": mode,
        "mode_name": mode_name,
        "profile_evidence": "supplier table plus successful isolated stable stream receipt",
        "link_port": link,
        "virtual_channel": link,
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


def empty_port(port):
    for key in (
        "part_number", "assigned_role", "physical_mapping_evidence", "serializer",
        "sensor_plugin", "extra_mode", "mode_name", "profile_evidence", "link_port",
        "virtual_channel", "native_input_format", "normalized_output_format", "width",
        "height", "fps",
    ):
        port[key] = None
    port["connection_status"] = "empty"
    port["qualification"] = {
        "electrical_link_verified": False,
        "physical_mapping_verified": False,
        "supplier_profile_verified": False,
        "stable_stream_verified": False,
    }


class HbnCameraTopologyTests(unittest.TestCase):
    def write_and_load(self, payload):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "topology.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return HbnCameraTopology.from_files(path, CATALOG)

    def ready_payload(self):
        payload = load_template()
        bind_camera(
            payload["ports"][0], part="702000865AA", role="front_left",
            plugin="imx623std", mode=2, mode_name="LCE_GM24F100D12_S2T8E6R0",
            link=0, native="RAW12",
        )
        bind_camera(
            payload["ports"][1], part="704001945AA", role="front",
            plugin="isx031std", mode=12, mode_name="BLDCAS_M25F198D4P1A1_S2R0T8E5",
            link=1, native="YUV422",
        )
        bind_camera(
            payload["ports"][2], part="702000865AA", role="front_right",
            plugin="imx623std", mode=2, mode_name="LCE_GM24F100D12_S2T8E6R0",
            link=2, native="RAW12",
        )
        empty_port(payload["ports"][3])
        payload["synchronization"] = {
            "timestamp_source": "vin_hardware",
            "hardware_fsync_verified": False,
            "maximum_pairing_skew_ms": 5.0,
        }
        return payload

    def ready_four_payload(self):
        payload = self.ready_payload()
        bind_camera(
            payload["ports"][3], part="704001942AA", role="rear",
            plugin="isx031std", mode=12,
            mode_name="BLDCAS_M25F198D4P1A1_S2R0T8E5",
            link=3, native="YUV422",
        )
        return payload

    def test_repository_template_loads_but_cannot_probe_or_capture(self) -> None:
        topology = HbnCameraTopology.from_files(TEMPLATE, CATALOG)
        with self.assertRaises(RuntimeError):
            topology.require_probe_ready("J2100_A")
        with self.assertRaises(RuntimeError):
            topology.require_three_camera_capture_ready()
        self.assertFalse(topology.three_camera_capture_ready)

    def test_complete_catalog_bound_topology_can_supply_scheduler_mapping(self) -> None:
        topology = self.write_and_load(self.ready_payload())
        topology.require_three_camera_capture_ready()
        self.assertEqual(topology.channel_by_role(), {
            "front_left": "j2100-a",
            "front": "j2100-b",
            "front_right": "j2100-c",
        })
        self.assertTrue(topology.require_probe_ready("J2100_A").probe_ready)

    def test_four_camera_topology_includes_rear_without_breaking_front_three(self) -> None:
        topology = self.write_and_load(self.ready_four_payload())
        topology.require_camera_capture_ready()
        self.assertFalse(topology.three_camera_capture_ready)
        self.assertTrue(topology.four_camera_capture_ready)
        self.assertEqual(topology.channel_by_role(), {
            "front_left": "j2100-a",
            "front": "j2100-b",
            "front_right": "j2100-c",
            "rear": "j2100-d",
        })

    def test_wrong_installed_mode_name_and_catalog_hash_fail_closed(self) -> None:
        payload = self.ready_payload()
        payload["ports"][0]["mode_name"] = "invented-mode"
        with self.assertRaisesRegex(ValueError, "absent or mismatched"):
            self.write_and_load(payload)
        payload = self.ready_payload()
        payload["catalog"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.write_and_load(payload)

    def test_unresolved_and_linked_ports_cannot_smuggle_identity_or_profile(self) -> None:
        payload = load_template()
        payload["ports"][1]["part_number"] = "704001945AA"
        with self.assertRaisesRegex(ValueError, "unresolved port"):
            self.write_and_load(payload)
        payload = load_template()
        payload["ports"][0]["extra_mode"] = 2
        with self.assertRaisesRegex(ValueError, "unbound supplier profile"):
            self.write_and_load(payload)

    def test_physical_role_receipt_can_be_saved_without_claiming_link(self) -> None:
        payload = load_template()
        port = payload["ports"][1]
        port.update({
            "connection_status": "physically_bound_unverified",
            "part_number": "702000865AA",
            "assigned_role": "front_left",
            "physical_mapping_evidence": "operator-authorized B=left assignment",
            "serializer": None,
            "qualification": {
                "electrical_link_verified": False,
                "physical_mapping_verified": False,
                "supplier_profile_verified": False,
                "stable_stream_verified": False,
            },
        })
        topology = self.write_and_load(payload)
        self.assertEqual(topology.port("J2100_B").assigned_role, "front_left")
        self.assertFalse(topology.port("J2100_B").probe_ready)

        port["qualification"]["electrical_link_verified"] = True
        with self.assertRaisesRegex(ValueError, "cannot claim qualification"):
            self.write_and_load(payload)

    def test_duplicate_vc_or_missing_role_never_becomes_capture_ready(self) -> None:
        payload = self.ready_payload()
        payload["ports"][2]["virtual_channel"] = 1
        topology = self.write_and_load(payload)
        self.assertFalse(topology.three_camera_capture_ready)

    def test_physical_j2100_port_cannot_be_bound_to_another_link_index(self) -> None:
        payload = self.ready_payload()
        payload["ports"][0]["link_port"] = 3
        with self.assertRaisesRegex(ValueError, "physical GMSL link index"):
            self.write_and_load(payload)

    def test_capture_requires_vin_timestamp_and_at_most_twenty_ms_skew(self) -> None:
        payload = self.ready_payload()
        payload["synchronization"]["timestamp_source"] = "host_monotonic"
        self.assertFalse(self.write_and_load(payload).three_camera_capture_ready)
        payload = self.ready_payload()
        payload["synchronization"]["maximum_pairing_skew_ms"] = 20.1
        self.assertFalse(self.write_and_load(payload).three_camera_capture_ready)
        payload = self.ready_payload()
        payload["ports"][2]["assigned_role"] = "front"
        topology = self.write_and_load(payload)
        self.assertFalse(topology.three_camera_capture_ready)


if __name__ == "__main__":
    unittest.main()
