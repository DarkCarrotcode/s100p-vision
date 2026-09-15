import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.service import _load_class_table


class ServiceConfigTests(unittest.TestCase):
    def _write(self, root: str, payload) -> Path:
        path = Path(root) / "classes.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_class_table_is_loaded_in_contiguous_model_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, {
                "model_outputs": [
                    {"class_id": 0, "class_name": "litter"},
                    {"class_id": 1, "class_name": "static_obstacle"},
                ]
            })
            self.assertEqual(
                _load_class_table(path),
                {0: "litter", 1: "static_obstacle"},
            )

    def test_sparse_duplicate_and_invalid_class_tables_fail_closed(self) -> None:
        bad = [
            {"model_outputs": [{"class_id": 1, "class_name": "litter"}]},
            {"model_outputs": [
                {"class_id": 0, "class_name": "litter"},
                {"class_id": 1, "class_name": "litter"},
            ]},
            {"model_outputs": [{"class_id": True, "class_name": "litter"}]},
            {"model_outputs": []},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, payload in enumerate(bad):
                with self.subTest(index=index):
                    with self.assertRaises(RuntimeError):
                        _load_class_table(self._write(directory, payload))


if __name__ == "__main__":
    unittest.main()
