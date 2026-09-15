from __future__ import annotations

import pytest

from tools.render_temporal_detection_audit import focus_box, select_worst_run_frames


def test_focus_box_expands_small_target_and_stays_in_image() -> None:
    crop = focus_box([[5.0, 5.0, 15.0, 15.0]], (1920, 1080))
    assert crop[0] == 0
    assert crop[1] == 0
    assert crop[2] > 15
    assert crop[3] > 15
    assert (crop[2] - crop[0]) / (crop[3] - crop[1]) == pytest.approx(3.0, rel=0.02)


def test_select_worst_run_frames_uses_sequence_and_numeric_bounds() -> None:
    report = {
        "temporal": {"worst_positive_runs": [{
            "sequence_id": "a", "start_frame": 2, "end_frame": 4,
        }]}
    }
    records = [
        {"sequence_id": "a", "frame_number": 4},
        {"sequence_id": "b", "frame_number": 3},
        {"sequence_id": "a", "frame_number": 2},
        {"sequence_id": "a", "frame_number": 8},
    ]
    selected = select_worst_run_frames(report, records, 1)
    assert [[item["frame_number"] for item in run] for run in selected] == [[2, 4]]
