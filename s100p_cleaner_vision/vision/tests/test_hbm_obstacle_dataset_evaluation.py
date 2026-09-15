import tempfile
import unittest
from pathlib import Path

from cleaner_vision.hbm_obstacle_dataset_evaluation import (
    match_instances,
    polygon_iou,
    read_yolo_polygons,
)


class HbmObstacleDatasetEvaluationTests(unittest.TestCase):
    def test_reads_segmentation_label_and_derives_bbox(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "label.txt"
            path.write_text("1 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6\n", encoding="utf-8")
            rows = read_yolo_polygons(path, width=100, height=50)
        self.assertEqual(rows[0]["class_id"], 1)
        self.assertEqual(rows[0]["bbox"], (10.0, 10.0, 40.0, 30.0))

    def test_mask_iou_and_class_threshold_matching(self) -> None:
        polygon = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        self.assertEqual(polygon_iou(polygon, polygon, width=20, height=20), 1.0)
        truth = [{"class_id": 0, "bbox": (0, 0, 10, 10), "polygon": polygon}]
        predictions = [{"class_id": 0, "score": 0.23, "bbox": (0, 0, 10, 10), "polygon": polygon}]
        self.assertEqual(match_instances(truth, predictions, class_id=0, score_threshold=0.23, iou_threshold=0.5, width=20, height=20, metric="mask"), (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
