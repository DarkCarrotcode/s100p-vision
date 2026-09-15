import unittest

from cleaner_vision.hbm_obstacle_threshold_selection import select_for_class


class HbmObstacleThresholdSelectionTests(unittest.TestCase):
    def test_selects_f1_and_recall_constrained_candidates(self) -> None:
        polygon = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        records = [{
            "width": 20,
            "height": 20,
            "truth": [{"class_id": 0, "bbox": (0, 0, 10, 10), "polygon": polygon}],
            "predictions": [
                {"class_id": 0, "score": 0.8, "bbox": (0, 0, 10, 10), "polygon": polygon},
                {"class_id": 0, "score": 0.2, "bbox": (12, 12, 18, 18), "polygon": ((12, 12), (18, 12), (18, 18), (12, 18))},
            ],
        }]
        result = select_for_class(
            records, class_id=0, thresholds=[0.1, 0.5, 0.9], minimum_recall=1.0
        )
        self.assertEqual(result["best_bbox_f1"]["threshold"], 0.5)
        self.assertEqual(
            result["highest_precision_meeting_recall_constraint"]["threshold"], 0.5
        )
        self.assertEqual(result["best_bbox_f1"]["mask_iou50"]["tp"], 1)


if __name__ == "__main__":
    unittest.main()
