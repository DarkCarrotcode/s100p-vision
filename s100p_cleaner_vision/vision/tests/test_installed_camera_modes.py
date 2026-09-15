import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "config" / "installed_camera_extra_modes_20260910.json"


class InstalledCameraModeCatalogTests(unittest.TestCase):
    def test_catalog_is_contiguous_and_fail_closed(self) -> None:
        payload = json.loads(CATALOG.read_text(encoding="utf-8"))
        self.assertFalse(payload["extraction"]["hardware_accessed"])
        self.assertFalse(payload["extraction"]["library_loaded_or_executed"])
        self.assertFalse(
            payload["selection_policy"]["automatic_mode_selection_allowed"]
        )

        expected = {"isx031std": 13, "imx623std": 8}
        for plugin_name, count in expected.items():
            modes = payload["plugins"][plugin_name]["modes"]
            self.assertEqual(len(modes), count)
            self.assertEqual(
                [mode["extra_mode"] for mode in modes], list(range(count))
            )
            self.assertEqual(len({mode["name"] for mode in modes}), count)

    def test_previously_probed_modes_match_static_tables(self) -> None:
        payload = json.loads(CATALOG.read_text(encoding="utf-8"))
        isx = payload["plugins"]["isx031std"]["modes"]
        imx = payload["plugins"]["imx623std"]["modes"]
        self.assertEqual(
            isx[12]["name"], "BLDCAS_M25F198D4P1A1_S2R0T8E5"
        )
        self.assertEqual(imx[2]["name"], "LCE_GM24F100D12_S2T8E6R0")


if __name__ == "__main__":
    unittest.main()
