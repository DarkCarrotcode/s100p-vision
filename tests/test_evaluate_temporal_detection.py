from __future__ import annotations

import pytest

from tools.evaluate_temporal_detection import (
    analyze_temporal_frames,
    match_frame,
    parse_frame_identity,
)


def _frame(sequence: str, number: int, *, positive: bool, hit: bool, fp: bool = False) -> dict:
    gt = 1 if positive else 0
    tp = 1 if positive and hit else 0
    return {
        "image_id": f"{sequence}_frame{number}",
        "sequence_id": sequence,
        "frame_number": number,
        "ground_truth_count": gt,
        "prediction_count": tp + int(fp),
        "tp": tp,
        "fp": int(fp),
        "fn": gt - tp,
        "ground_truth_positive": positive,
        "has_true_positive": hit,
        "has_false_positive": fp,
    }


def test_parse_frame_identity_uses_last_frame_suffix() -> None:
    assert parse_frame_identity("capture_frame_part_frame123") == ("capture_frame_part", 123)
    with pytest.raises(ValueError, match="_frame"):
        parse_frame_identity("capture_123")


def test_match_frame_score_order_is_one_to_one() -> None:
    truth = [{"label": "litter", "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]}]
    predictions = [
        {"label": "litter", "score": 0.9, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
        {"label": "litter", "score": 0.8, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
        {"label": "other", "score": 0.7, "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
    ]
    result = match_frame(truth, predictions, 0.5)
    assert result == {
        "ground_truth_count": 1,
        "prediction_count": 3,
        "tp": 1,
        "fp": 2,
        "fn": 0,
        "ground_truth_positive": True,
        "has_true_positive": True,
        "has_false_positive": True,
    }


def test_temporal_analysis_reports_miss_streaks_confirmation_and_empty_false_alarm() -> None:
    frames = [
        _frame("a", 1, positive=True, hit=False),
        _frame("a", 2, positive=True, hit=True),
        _frame("a", 3, positive=True, hit=False),
        _frame("a", 4, positive=True, hit=True),
        _frame("a", 5, positive=False, hit=False, fp=True),
        _frame("a", 9, positive=True, hit=False),
        _frame("a", 10, positive=True, hit=False),
        _frame("b", 1, positive=False, hit=False),
    ]
    result = analyze_temporal_frames(frames, max_frame_gap=1, confirmation_window_frames=3)
    assert result["sequences"] == 2
    assert result["contiguous_clips"] == 3
    assert result["positive_frames"] == 6
    assert result["positive_frames_with_true_positive"] == 2
    assert result["positive_frame_hit_rate"] == pytest.approx(2 / 6)
    assert result["empty_frames"] == 2
    assert result["empty_frames_with_false_positive"] == 1
    assert result["empty_frame_false_alarm_rate"] == 0.5
    assert result["positive_runs"] == 2
    assert result["positive_runs_with_at_least_two_observations"] == 2
    assert result["positive_runs_with_two_hit_confirmation"] == 1
    assert result["two_hit_confirmation_rate"] == 0.5
    assert result["longest_positive_miss_streak_observations"] == 2
    assert result["instance_metrics"]["tp"] == 2
    assert result["instance_metrics"]["fn"] == 4


def test_temporal_analysis_rejects_duplicate_sequence_frame_identity() -> None:
    duplicate = _frame("a", 1, positive=True, hit=True)
    with pytest.raises(ValueError, match="duplicate"):
        analyze_temporal_frames([duplicate, dict(duplicate)])


def test_temporal_analysis_uses_null_for_undefined_rates() -> None:
    result = analyze_temporal_frames([_frame("a", 1, positive=True, hit=True)])
    assert result["empty_frames"] == 0
    assert result["empty_frame_false_alarm_rate"] is None
    assert result["positive_runs_with_at_least_two_observations"] == 0
    assert result["two_hit_confirmation_rate"] is None
