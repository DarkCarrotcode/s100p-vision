from __future__ import annotations

import unittest
from pathlib import Path
import json

import numpy as np

from tools.prepare_goose_leaf_yolo import mask_to_segments, pairs_below


class GooseLeafYoloTests(unittest.TestCase):
    def test_extracts_large_leaf_component_only(self) -> None:
        mask = np.zeros((100, 120), dtype=np.uint8)
        mask[20:60, 30:90] = 5
        mask[2:4, 2:4] = 5
        segments = mask_to_segments(mask, minimum_area=400)
        self.assertEqual(len(segments), 1)
        self.assertGreaterEqual(len(segments[0]), 4)

    def test_rejects_color_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            mask_to_segments(np.zeros((10, 10, 3), dtype=np.uint8))

    def test_excludes_capture_sequence(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for sequence in ("train_only", "shared_val"):
                (root / "images" / sequence).mkdir(parents=True)
                (root / "labels" / sequence).mkdir(parents=True)
                (root / "images" / sequence / "frame.png").touch()
                (root / "labels" / sequence / "frame.png").touch()

            pairs = pairs_below(root, {"shared_val"})

            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][0].parent.name, "train_only")

    def test_pairs_follow_subset_report_not_extra_directory_files(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for stem in ("listed", "extra"):
                (root / "images" / "seq").mkdir(parents=True, exist_ok=True)
                (root / "labels" / "seq").mkdir(parents=True, exist_ok=True)
                (root / "images" / "seq" / f"{stem}.png").write_bytes(b"image")
                (root / "labels" / "seq" / f"{stem}.png").write_bytes(b"mask")
            (root / "subset_report.json").write_text(
                json.dumps(
                    {
                        "selected_count": 1,
                        "records": [{"sequence": "seq", "stem": "listed"}],
                    }
                ),
                encoding="utf-8",
            )
            pairs = pairs_below(root)
            self.assertEqual([pair[0].stem for pair in pairs], ["listed"])

    def test_pairs_reject_subset_report_count_mismatch(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "subset_report.json").write_text(
                json.dumps({"selected_count": 2, "records": []}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "membership/count"):
                pairs_below(root)


if __name__ == "__main__":
    unittest.main()
