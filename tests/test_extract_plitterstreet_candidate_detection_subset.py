from __future__ import annotations

from tools.extract_plitterstreet_candidate_detection_subset import (
    choose_training_frames,
    yolo_line,
)
from tools.extract_plitterstreet_grouped_eval import choose_one_per_group


def test_candidate_detection_yolo_line_preserves_runtime_class_id() -> None:
    line = yolo_line({"id": 7, "bbox": [20, 10, 40, 20]}, 100, 50, 3)
    assert line == "3 0.400000000 0.400000000 0.400000000 0.400000000"


def test_training_expansion_is_deterministic_and_train_group_local() -> None:
    dataset = {
        "categories": [
            {"id": 1, "name": "Plastic"},
            {"id": 2, "name": "Pile"},
            {"id": 3, "name": "Face mask"},
            {"id": 4, "name": "Trash bin"},
        ],
        "images": [
            {"id": 1, "file_name": "g1-a.jpg", "capture_group": "g1"},
            {"id": 2, "file_name": "g1-b.jpg", "capture_group": "g1"},
            {"id": 3, "file_name": "g1-c.jpg", "capture_group": "g1"},
            {"id": 4, "file_name": "g2-a.jpg", "capture_group": "g2"},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 1},
            {"image_id": 2, "category_id": 2},
            {"image_id": 2, "category_id": 3},
            {"image_id": 3, "category_id": 4},
            {"image_id": 4, "category_id": 1},
        ],
    }
    anchors = choose_one_per_group(dataset)
    selected = choose_training_frames(dataset, rare_per_group=1)

    assert selected == choose_training_frames(dataset, rare_per_group=1)
    assert {row["id"] for row in anchors} <= {row["id"] for row in selected}
    assert {2, 3} <= {row["id"] for row in selected}
    assert {row["capture_group"] for row in selected} == {"g1", "g2"}
    assert choose_training_frames(dataset, rare_per_group=0) == anchors
