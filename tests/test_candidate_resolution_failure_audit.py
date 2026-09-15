from tools.audit_candidate_resolution_failures import (
    aggregate_frame_counts,
    failure_tags,
    input_box_strata,
    match_frame,
    rank_review_frames,
    recall_by_640_input_stratum,
)


def truth(label: str, box: list[float]) -> dict:
    return {"image_id": "frame.jpg", "label": label, "bbox_xyxy": box}


def prediction(label: str, score: float, box: list[float]) -> dict:
    return {"label": label, "score": score, "bbox_xyxy": box}


def test_match_frame_uses_score_order_and_class_identity() -> None:
    result = match_frame(
        [
            truth("candidate_plastic", [0, 0, 10, 10]),
            truth("bin", [20, 20, 30, 30]),
        ],
        [
            prediction("candidate_plastic", 0.9, [0, 0, 10, 10]),
            prediction("candidate_plastic", 0.8, [0, 0, 10, 10]),
            prediction("candidate_plastic", 0.7, [20, 20, 30, 30]),
            prediction("bin", 0.6, [20, 20, 30, 30]),
        ],
    )
    assert result["counts"] == {"tp": 2, "fp": 2, "fn": 0}
    plastic = result["counts_by_class"]["candidate_plastic"]
    assert plastic == {"tp": 1, "fp": 2, "fn": 0}
    assert [row["matched"] for row in result["predictions"] if row["label"] == "candidate_plastic"] == [
        True,
        False,
        False,
    ]


def test_match_frame_keeps_missed_truth_and_rejects_unknown_class() -> None:
    result = match_frame([truth("candidate_pile", [0, 0, 10, 10])], [])
    assert result["counts"] == {"tp": 0, "fp": 0, "fn": 1}
    try:
        match_frame([], [prediction("unknown", 0.9, [0, 0, 1, 1])])
    except ValueError as error:
        assert "unknown classes" in str(error)
    else:
        raise AssertionError("unknown prediction class was accepted")


def test_input_strata_use_model_letterbox_scale() -> None:
    rows = [
        truth("candidate_plastic", [0, 0, 10, 10]),
        truth("candidate_pile", [0, 0, 30, 10]),
        truth("bin", [0, 0, 50, 50]),
    ]
    # 1000x500 -> 640 input scale 0.64, yielding max sides 6.4, 19.2, 32.
    assert input_box_strata(rows, (1000, 500), 640) == {
        "tiny_le_6px": 0,
        "small_6_to_12px": 1,
        "regular_gt_12px": 2,
    }


def frame(image_id: str, base: dict, candidate: dict, tiny: int = 0) -> dict:
    row = {
        "image_id": image_id,
        "truth_strata_640": {
            "tiny_le_6px": tiny,
            "small_6_to_12px": 0,
            "regular_gt_12px": 0,
        },
        "baseline_640": {"counts": base},
        "candidate_960": {"counts": candidate},
        "candidate_960_minus_baseline_640": {
            key: candidate[key] - base[key] for key in ("tp", "fp", "fn")
        },
    }
    row["failure_tags"] = failure_tags(row)
    return row


def test_review_ranking_prioritizes_count_change_then_errors() -> None:
    rows = [
        frame("stable.jpg", {"tp": 1, "fp": 4, "fn": 1}, {"tp": 1, "fp": 4, "fn": 1}),
        frame("changed.jpg", {"tp": 1, "fp": 3, "fn": 2}, {"tp": 2, "fp": 0, "fn": 1}),
        frame("small_change.jpg", {"tp": 1, "fp": 1, "fn": 0}, {"tp": 1, "fp": 0, "fn": 0}),
    ]
    ranked = rank_review_frames(rows, 2)
    assert [row["image_id"] for row in ranked] == ["changed.jpg", "small_change.jpg"]
    assert "960_fp_reduction" in ranked[0]["failure_tags"]
    assert "960_tp_gain" in ranked[0]["failure_tags"]


def test_aggregate_frame_counts_recomputes_micro_metrics() -> None:
    rows = [
        frame("a.jpg", {"tp": 2, "fp": 1, "fn": 1}, {"tp": 3, "fp": 0, "fn": 0}),
        frame("b.jpg", {"tp": 1, "fp": 2, "fn": 0}, {"tp": 1, "fp": 1, "fn": 0}),
    ]
    result = aggregate_frame_counts(rows, "baseline_640")
    assert result["tp"] == 3
    assert result["fp"] == 3
    assert result["fn"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.75


def test_recall_by_stratum_compares_identical_truth_instances() -> None:
    frame_truth = [
        truth("candidate_plastic", [0, 0, 5, 5]),
        truth("candidate_pile", [0, 0, 10, 10]),
        truth("bin", [0, 0, 20, 20]),
    ]
    baseline = match_frame(
        frame_truth,
        [prediction("candidate_plastic", 0.9, [0, 0, 5, 5])],
    )
    candidate = match_frame(
        frame_truth,
        [
            prediction("candidate_plastic", 0.9, [0, 0, 5, 5]),
            prediction("candidate_pile", 0.9, [0, 0, 10, 10]),
            prediction("bin", 0.9, [0, 0, 20, 20]),
        ],
    )
    result = recall_by_640_input_stratum(
        [
            {
                "image_size": [640, 640],
                "baseline_640": baseline,
                "candidate_960": candidate,
            }
        ]
    )
    assert result["tiny_le_6px"]["truth"] == 1
    assert result["tiny_le_6px"]["baseline_640"]["recall"] == 1.0
    assert result["small_6_to_12px"]["candidate_960"]["recall"] == 1.0
    assert result["regular_gt_12px"]["candidate_960_minus_baseline_640_tp"] == 1
