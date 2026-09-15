from tools.select_candidate_small_box_thresholds import (
    filter_size_aware,
    prediction_max_side_input_px,
    select_small_threshold,
)


CLASSES = ("candidate_plastic", "candidate_pile", "candidate_face_mask", "bin")


def row(image_id: str, label: str, score: float, box: list[float]) -> dict:
    return {"image_id": image_id, "label": label, "score": score, "bbox_xyxy": box}


def test_prediction_size_is_measured_after_letterbox_scaling() -> None:
    prediction = row("frame.jpg", "candidate_plastic", 0.5, [0, 0, 20, 10])
    assert prediction_max_side_input_px(prediction, (1920, 1080), 960) == 10.0


def test_filter_uses_lower_threshold_only_for_small_prediction_boxes() -> None:
    regular = {label: 0.5 for label in CLASSES}
    small = {label: 0.2 for label in CLASSES}
    predictions = [
        row("frame.jpg", "candidate_plastic", 0.3, [0, 0, 10, 10]),
        row("frame.jpg", "candidate_plastic", 0.3, [0, 0, 30, 30]),
    ]
    selected = filter_size_aware(
        predictions,
        image_sizes={"frame.jpg": (960, 960)},
        input_size=960,
        small_cutoff_px=18,
        regular_thresholds=regular,
        small_thresholds=small,
    )
    assert len(selected) == 1
    assert selected[0]["runtime_size_bin"] == "small"


def test_selector_recovers_small_true_positive_when_f1_improves() -> None:
    truths = [
        {"image_id": "a.jpg", "label": "candidate_plastic", "bbox_xyxy": [0, 0, 10, 10]},
        {"image_id": "b.jpg", "label": "candidate_plastic", "bbox_xyxy": [0, 0, 30, 30]},
    ]
    predictions = [
        row("a.jpg", "candidate_plastic", 0.3, [0, 0, 10, 10]),
        row("b.jpg", "candidate_plastic", 0.8, [0, 0, 30, 30]),
    ]
    result = select_small_threshold(
        label="candidate_plastic",
        truth=truths,
        predictions=predictions,
        image_sizes={"a.jpg": (960, 960), "b.jpg": (960, 960)},
        input_size=960,
        cutoff_px=18,
        regular_threshold=0.5,
        inference_floor=0.1,
        step=0.1,
        minimum_recall=0.5,
    )
    assert result["selected_small_threshold"] == 0.3
    assert result["validation"]["tp"] == 2
    assert result["validation"]["fp"] == 0
    assert result["validation"]["f1"] == 1.0


def test_selector_keeps_regular_threshold_when_lowering_only_adds_false_positive() -> None:
    truths = [
        {"image_id": "a.jpg", "label": "candidate_plastic", "bbox_xyxy": [0, 0, 10, 10]}
    ]
    predictions = [
        row("a.jpg", "candidate_plastic", 0.8, [0, 0, 10, 10]),
        row("a.jpg", "candidate_plastic", 0.2, [20, 20, 25, 25]),
    ]
    result = select_small_threshold(
        label="candidate_plastic",
        truth=truths,
        predictions=predictions,
        image_sizes={"a.jpg": (960, 960)},
        input_size=960,
        cutoff_px=18,
        regular_threshold=0.5,
        inference_floor=0.1,
        step=0.1,
        minimum_recall=0.5,
    )
    assert result["selected_small_threshold"] == 0.5
    assert result["validation"]["fp"] == 0
