from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from tools.prepare_joint_yolo import prepare_joint_dataset


class PrepareJointYoloTests(unittest.TestCase):
    def make_source(self, root: Path, name: str, train_count: int) -> Path:
        source = root / name
        for split, count in (("train", train_count), ("val", 1), ("test", 1)):
            (source / "images" / split).mkdir(parents=True)
            (source / "labels" / split).mkdir(parents=True)
            for index in range(count):
                stem = f"{name}_{split}_{index}"
                Image.new("RGB", (16, 16), (index, 0, 0)).save(
                    source / "images" / split / f"{stem}.jpg"
                )
                (source / "labels" / split / f"{stem}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
        return source

    def test_balances_train_but_not_validation_or_test(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            small = self.make_source(root, "small", 2)
            large = self.make_source(root, "large", 5)
            output = root / "joint"
            report = prepare_joint_dataset([("small", small), ("large", large)], output, seed=7)

            self.assertEqual(report["target_train_records_per_source"], 5)
            self.assertEqual(report["joint_train_records"], 10)
            self.assertEqual(report["joint_val_unique_images"], 2)
            self.assertEqual(report["joint_test_unique_images"], 2)
            train_lines = (output / "train.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum("/small/" in line for line in train_lines), 5)
            self.assertEqual(sum("/large/" in line for line in train_lines), 5)

    def test_rejects_missing_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.make_source(root, "first", 1)
            second = self.make_source(root, "second", 1)
            (first / "labels" / "train" / "first_train_0.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                prepare_joint_dataset([("first", first), ("second", second)], root / "joint")

    def test_excludes_truncated_image_before_resampling(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.make_source(root, "first", 2)
            second = self.make_source(root, "second", 2)
            damaged = first / "images" / "train" / "first_train_0.jpg"
            damaged.write_bytes(damaged.read_bytes()[:-20])
            report = prepare_joint_dataset([("first", first), ("second", second)], root / "joint")

            excluded = report["sources"]["first"]["splits"]["train"]["corrupt_images_excluded"]
            self.assertEqual(len(excluded), 1)
            self.assertIn("first_train_0.jpg", excluded[0]["image"])
            train_lines = (root / "joint" / "train.txt").read_text(encoding="utf-8").splitlines()
            self.assertFalse(any("first_train_0.jpg" in line for line in train_lines))


if __name__ == "__main__":
    unittest.main()
