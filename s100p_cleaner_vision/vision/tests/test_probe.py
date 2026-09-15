import unittest
from unittest.mock import patch

from cleaner_vision.probe import collect_probe


class ProbeTests(unittest.TestCase):
    def test_probe_is_explicitly_read_only_and_versioned(self) -> None:
        with patch("cleaner_vision.probe._run_optional") as run_optional:
            run_optional.return_value = {"available": False, "command": "mocked"}
            payload = collect_probe()

        self.assertEqual(payload["schema"], "cleaner.vision-hardware-probe/1.1")
        self.assertFalse(payload["mutation_performed"])
        self.assertIn("camera", payload)
        self.assertIn("toolchain", payload)
        self.assertIn("resources", payload)
        self.assertIn("video4linux_sysfs_metadata", payload["camera"])
        self.assertIn("v4l2_capabilities_by_node", payload["camera"])
        self.assertIn("media_topologies_by_node", payload["camera"])
        self.assertIn("i2c_inventory", payload["camera"])
        self.assertIn("device_tree", payload["camera"])
        self.assertIn("camera_related_tree_entries", payload["camera"]["device_tree"])
        self.assertIn("kernel_camera_log", payload["camera"])
        self.assertIn("vendor_camera_assets", payload["camera"])
        self.assertIn("loaded_camera_kernel_modules", payload["camera"])
        self.assertIn("drobotics_release_candidates", payload["toolchain"])
        self.assertIn("thermal_zones", payload["resources"])


if __name__ == "__main__":
    unittest.main()
