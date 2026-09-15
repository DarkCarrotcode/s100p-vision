from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sanitation_vision.map_evaluation import (
    MapEvaluationPair,
    assert_same_geometry,
    directed_distance_summary,
    evaluate_map_pairs,
)
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid


def grid() -> SemanticOccupancyGrid:
    result = SemanticOccupancyGrid(GridConfig(width_m=2, height_m=2, resolution_m=0.1, origin_x_m=0, origin_y_m=0))
    result.static_log_odds[4:7, 4:7] = 4
    result.dynamic_log_odds[10:13, 10:13] = 4
    result.litter_score[15:17, 3:5] = 1
    return result


def test_identical_semantic_maps_pass() -> None:
    truth = grid()
    prediction = grid()
    result = evaluate_map_pairs([(truth, prediction)])
    assert result["passed"]
    assert result["aggregate"]["combined_obstacle"]["iou"] == 1.0
    assert result["obstacle_location_error"]["symmetric_p95_m"] == 0.0


def test_shifted_and_missing_obstacles_fail_iou_or_location() -> None:
    truth = grid()
    prediction = grid()
    prediction.static_log_odds[:] = 0
    prediction.dynamic_log_odds[:] = 0
    prediction.static_log_odds[4:7, 9:12] = 4
    result = evaluate_map_pairs([(truth, prediction)])
    assert not result["passed"]
    assert not result["checks"]["static_obstacle_iou"]
    assert not result["checks"]["obstacle_location_p95_m"]


def test_directed_distance_uses_metric_resolution() -> None:
    source = np.zeros((5, 5), dtype=bool)
    target = np.zeros((5, 5), dtype=bool)
    source[1, 1] = True
    target[1, 3] = True
    assert directed_distance_summary(source, target, 0.1)["p95_m"] == pytest.approx(0.2)


def test_mismatched_grid_geometry_is_rejected() -> None:
    truth = grid()
    prediction = SemanticOccupancyGrid(GridConfig(width_m=2, height_m=2, resolution_m=0.2, origin_x_m=0, origin_y_m=0))
    with pytest.raises(ValueError, match="geometry differs"):
        assert_same_geometry(truth, prediction)


def evidence_pair(
    *,
    truth: SemanticOccupancyGrid | None = None,
    prediction: SemanticOccupancyGrid | None = None,
    pair_id: str = "pair-1",
    truth_timestamp_s: float = 1.0,
    prediction_timestamp_s: float = 1.02,
    capture_group: str = "video-1",
    truth_frame_id: str = "map",
    prediction_frame_id: str = "map",
    valid_mask: np.ndarray | None = None,
    critical_mask: np.ndarray | None = None,
) -> MapEvaluationPair:
    normalized_valid = np.ones((20, 20), dtype=bool) if valid_mask is None else valid_mask
    return MapEvaluationPair(
        truth=grid() if truth is None else truth,
        prediction=grid() if prediction is None else prediction,
        pair_id=pair_id,
        valid_mask=normalized_valid,
        critical_mask=(
            np.asarray(normalized_valid, dtype=bool).copy()
            if critical_mask is None else critical_mask
        ),
        truth_timestamp_s=truth_timestamp_s,
        prediction_timestamp_s=prediction_timestamp_s,
        capture_group=capture_group,
        capture_session="day-1",
        capture_route="route-1",
        truth_frame_id=truth_frame_id,
        prediction_frame_id=prediction_frame_id,
        truth_source="lidar_manual",
    )


def strict(pair_rows: list[MapEvaluationPair], **kwargs) -> dict:
    options = {
        "require_pair_evidence": True,
        "minimum_pairs": 1,
        "minimum_capture_groups": 1,
        "minimum_sessions": 1,
        "minimum_routes": 1,
        "minimum_valid_coverage": 0.2,
        "minimum_obstacle_truth_pairs": 1,
        "minimum_dynamic_truth_pairs": 1,
        "minimum_litter_truth_pairs": 1,
        "minimum_critical_valid_coverage": 0.2,
        "minimum_critical_obstacle_truth_pairs": 1,
        "minimum_critical_obstacle_components": 1,
    }
    options.update(kwargs)
    return evaluate_map_pairs(pair_rows, **options)


def test_strict_map_pair_with_valid_mask_time_and_provenance_passes() -> None:
    result = strict([evidence_pair()])
    assert result["passed"]
    assert result["schema"] == "sanitation-map-acceptance/2"
    assert result["pair_reports"][0]["timestamp_delta_s"] == pytest.approx(0.02)
    assert result["evidence_support"]["capture_groups"] == 1
    assert result["critical_obstacle"]["component_recall"] == 1.0


def test_invalid_truth_region_is_excluded_from_metrics() -> None:
    truth = grid()
    prediction = grid()
    prediction.static_log_odds[0, 0] = 4
    valid = np.ones((20, 20), dtype=bool)
    valid[0, 0] = False
    pair = evidence_pair(truth=truth, prediction=prediction, valid_mask=valid)
    result = strict([pair])
    assert result["passed"]
    assert result["aggregate"]["static_obstacle"]["fp_cells"] == 0
    assert result["pair_reports"][0]["valid_cells"] == 399


def test_timestamp_or_coordinate_frame_mismatch_fails_strict_map_evidence() -> None:
    late = strict([evidence_pair(prediction_timestamp_s=1.2)])
    assert not late["checks"]["timestamps_synchronized"]
    wrong_frame = strict([evidence_pair(prediction_frame_id="another-map")])
    assert not wrong_frame["checks"]["coordinate_frames_match"]


def test_many_pairs_from_one_sequence_do_not_meet_independent_group_gate() -> None:
    pairs = [evidence_pair(pair_id=f"pair-{index}") for index in range(5)]
    result = strict(pairs, minimum_pairs=5, minimum_capture_groups=2)
    assert result["aggregate"]["combined_obstacle"]["iou"] == 1.0
    assert not result["passed"]
    assert not result["checks"]["minimum_capture_groups"]


def test_missing_mask_or_same_pipeline_truth_source_fails_strict_evidence() -> None:
    missing_mask = strict([replace(evidence_pair(), valid_mask=None)])
    assert not missing_mask["checks"]["valid_masks_present"]

    missing_critical = strict([replace(evidence_pair(), critical_mask=None)])
    assert not missing_critical["checks"]["critical_masks_present"]

    same_pipeline = strict([replace(evidence_pair(), truth_source="model_under_test")])
    assert not same_pipeline["checks"]["independent_truth_sources"]


def test_small_corridor_obstacle_cannot_hide_behind_large_wall_metrics() -> None:
    truth = SemanticOccupancyGrid(
        GridConfig(width_m=2, height_m=2, resolution_m=0.1, origin_x_m=0, origin_y_m=0)
    )
    prediction = SemanticOccupancyGrid(truth.config)
    truth.static_log_odds[1:11, 1:11] = 4
    prediction.static_log_odds[1:11, 1:11] = 4
    truth.static_log_odds[18, 18] = 4
    critical = np.zeros((20, 20), dtype=bool)
    critical[17:20, 17:20] = True
    pair = evidence_pair(truth=truth, prediction=prediction, critical_mask=critical)
    result = strict(
        [pair],
        minimum_dynamic_truth_pairs=0,
        minimum_litter_truth_pairs=0,
        minimum_critical_valid_coverage=0.01,
        maximum_critical_component_match_error_m=0.1,
    )
    assert result["aggregate"]["combined_obstacle"]["recall"] > 0.99
    assert result["checks"]["combined_obstacle_recall"]
    assert result["checks"]["obstacle_location_p95_m"]
    assert result["critical_obstacle"]["recall"] == 0.0
    assert result["critical_obstacle"]["component_recall"] == 0.0
    assert not result["passed"]
