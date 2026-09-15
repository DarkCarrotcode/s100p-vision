from tools.render_lost_and_found_validation_review import choose_review_rows


def test_review_rows_are_quantile_spaced_and_positive_only() -> None:
    rows = [
        {"iou": 0.9, "truth_pixels": 1},
        {"iou": 0.1, "truth_pixels": 1},
        {"iou": 0.5, "truth_pixels": 1},
        {"iou": 0.0, "truth_pixels": 0},
    ]
    assert [row["iou"] for row in choose_review_rows(rows, 3)] == [0.1, 0.5, 0.9]
