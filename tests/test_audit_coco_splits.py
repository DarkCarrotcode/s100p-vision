from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.audit_coco_splits import audit_coco_splits


class AuditCocoSplitsTests(unittest.TestCase):
    def write_split(self, path: Path, image_id: int, file_name: str, source_path: str) -> None:
        payload = {
            "images": [{"id": image_id, "file_name": file_name, "path": source_path}],
            "annotations": [
                {"id": image_id, "image_id": image_id, "category_id": 1, "bbox": [0, 0, 4, 5]}
            ],
            "categories": [{"id": 1, "name": "litter"}],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_reports_group_leak_without_filename_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {}
            for index, split in enumerate(("train", "val", "test"), 1):
                files[split] = root / f"{split}.json"
                self.write_split(
                    files[split], index, f"frame_{index}.jpg", f"/datasets/route_a/frame_{index}.jpg"
                )
            report = audit_coco_splits(files)
            self.assertEqual(report["filename_overlap"]["train/val"], 0)
            self.assertEqual(report["capture_group_overlap"]["train/val"]["count"], 1)
            self.assertEqual(report["splits"]["train"]["median_bbox_area_px2"], 20.0)
            self.assertTrue(report["splits"]["train"]["integrity"]["valid"])
            self.assertEqual(report["image_id_overlap"]["train/val"], 0)

    def test_explicit_capture_group_takes_precedence(self) -> None:
        image = {
            "file_name": "frame.jpg",
            "path": "/datasets/shared/frame.jpg",
            "capture_group": "route-17",
        }
        from tools.audit_coco_splits import capture_group
        self.assertEqual(capture_group(image), "route-17")

    def test_reports_invalid_and_duplicate_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {}
            for index, split in enumerate(("train", "val", "test"), 1):
                files[split] = root / f"{split}.json"
                payload = {
                    "images": [{
                        "id": index, "file_name": f"frame_{index}.jpg",
                        "path": f"/datasets/route_{split}/frame_{index}.jpg",
                        "width": 10, "height": 10,
                    }],
                    "annotations": [
                        {"id": index * 10, "image_id": index, "category_id": 1,
                         "bbox": [8, 8, 4, 4], "area": 16},
                        {"id": index * 10 + 1, "image_id": index, "category_id": 1,
                         "bbox": [8, 8, 4, 4], "area": 16},
                        {"id": index * 10 + 2, "image_id": index, "category_id": 1,
                         "bbox": [0, 0, 0, 2], "area": 0},
                    ],
                    "categories": [{"id": 1, "name": "litter"}],
                }
                files[split].write_text(json.dumps(payload), encoding="utf-8")
            report = audit_coco_splits(files)
            integrity = report["splits"]["train"]["integrity"]
            self.assertFalse(integrity["valid"])
            self.assertFalse(integrity["valid_for_detection"])
            self.assertFalse(integrity["valid_for_segmentation"])
            self.assertEqual(integrity["out_of_bounds_bbox_count"], 2)
            self.assertEqual(integrity["invalid_bbox_count"], 1)
            self.assertEqual(integrity["exact_duplicate_box_groups"], 1)
            self.assertEqual(integrity["exact_duplicate_box_annotations"], 1)

    def test_polygon_area_may_differ_from_bbox_area_without_breaking_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {}
            for index, split in enumerate(("train", "val", "test"), 1):
                files[split] = root / f"{split}.json"
                payload = {
                    "images": [{
                        "id": index, "file_name": f"frame_{index}.jpg",
                        "path": f"/datasets/route_{split}/frame_{index}.jpg",
                        "width": 10, "height": 10,
                    }],
                    "annotations": [{
                        "id": index, "image_id": index, "category_id": 1,
                        "bbox": [0, 0, 4, 5], "area": 10,
                        "isbbox": True,
                        "segmentation": [[0, 0, 4, 0, 0, 5]],
                    }],
                    "categories": [{"id": 1, "name": "litter"}],
                }
                files[split].write_text(json.dumps(payload), encoding="utf-8")
            report = audit_coco_splits(files)
            integrity = report["splits"]["train"]["integrity"]
            self.assertEqual(integrity["bbox_area_mismatch_count"], 1)
            self.assertTrue(integrity["valid_for_detection"])
            self.assertTrue(integrity["valid_for_segmentation"])


if __name__ == "__main__":
    unittest.main()
