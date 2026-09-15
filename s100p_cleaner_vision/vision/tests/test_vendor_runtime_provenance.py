import hashlib
import json
import unittest
from pathlib import Path


class VendorRuntimeProvenanceTests(unittest.TestCase):
    def test_vendored_decoder_matches_bound_hashes(self) -> None:
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (root / "config" / "vendor_runtime_provenance.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(manifest["deployment_claim"], "not_deployed_not_board_verified")
        self.assertEqual(
            manifest["scope"],
            "phase_b_image_replay_and_offline_map_route_preview",
        )
        for item in manifest["files"]:
            path = root / item["path"]
            with self.subTest(path=item["path"]):
                self.assertTrue(path.is_file())
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    item["sha256"],
                )


if __name__ == "__main__":
    unittest.main()
