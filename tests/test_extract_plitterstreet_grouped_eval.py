from __future__ import annotations

from tools.extract_plitterstreet_grouped_eval import (
    candidate_annotations,
    choose_one_per_group,
    yolo_detection_line,
)


def test_choose_one_per_group_is_atomic_deterministic_and_label_agnostic() -> None:
    dataset = {
        "images": [
            {"id": 1, "capture_group": "g1", "file_name": "a.jpg"},
            {"id": 2, "capture_group": "g1", "file_name": "b.jpg"},
            {"id": 3, "capture_group": "g2", "file_name": "c.jpg"},
        ]
    }
    first = choose_one_per_group(dataset)
    second = choose_one_per_group({"images": list(reversed(dataset["images"]))})
    assert first == second
    assert len(first) == 2
    assert {item["capture_group"] for item in first} == {"g1", "g2"}


def test_candidate_annotations_excludes_trash_bin() -> None:
    annotations = [
        {"id": 1, "category_id": 1},
        {"id": 2, "category_id": 2},
        {"id": 3, "category_id": 3},
        {"id": 4, "category_id": 4},
    ]
    categories = {1: "Plastic", 2: "Pile", 3: "Face mask", 4: "Trash bin"}
    assert [item["id"] for item in candidate_annotations(annotations, categories)] == [1, 2, 3]


def test_yolo_detection_line_is_normalized() -> None:
    line = yolo_detection_line({"bbox": [20, 10, 40, 20]}, width=100, height=50)
    assert line == "0 0.400000000 0.400000000 0.400000000 0.400000000"
