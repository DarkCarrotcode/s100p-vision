from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cleaner_vision.replay import iter_images


class ReplayTests(unittest.TestCase):
    def test_image_sequence_is_sorted_and_filters_non_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.jpg").write_bytes(b"")
            (root / "a.png").write_bytes(b"")
            (root / "c.txt").write_text("ignore", encoding="utf-8")
            self.assertEqual([path.name for path in iter_images(root)], ["a.png", "b.jpg"])


if __name__ == "__main__":
    unittest.main()

