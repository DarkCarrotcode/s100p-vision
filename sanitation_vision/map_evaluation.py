from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .mapping import SemanticOccupancyGrid
from .deployment_evidence import canonical_sha256, is_sha256


MAP_ACCEPTANCE_LIMITS = {
    "minimum_static_iou": 0.70,
    "minimum_dynamic_iou": 0.60,
    "minimum_combined_recall": 0.90,
    "minimum_litter_iou": 0.50,
    "maximum_obstacle_p95_error_m": 0.20,
    "maximum_timestamp_delta_s": 0.05,
    "minimum_pairs": 100,
    "minimum_capture_groups": 10,
    "minimum_sessions": 3,
    "minimum_routes": 3,
    "minimum_valid_coverage": 0.20,
    "minimum_obstacle_truth_pairs": 30,
    "minimum_dynamic_truth_pairs": 10,
    "minimum_litter_truth_pairs": 30,
    "minimum_critical_obstacle_recall": 0.98,
    "minimum_critical_component_recall": 0.95,
    "maximum_critical_component_match_error_m": 0.20,
    "minimum_critical_valid_coverage": 0.10,
    "minimum_critical_obstacle_truth_pairs": 30,
    "minimum_critical_obstacle_components": 50,
}
MAP_ACCEPTANCE_FIXED_THRESHOLDS = {
    "truth_obstacle_probability": 0.62,
    "prediction_obstacle_probability": 0.62,
    "truth_litter_score": 0.40,
    "prediction_litter_score": 0.40,
}


def validate_target_map_acceptance(payload: Any) -> dict[str, Any]:
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == "sanitation-map-acceptance/2"
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("passed") is True
    ):
        raise ValueError("target safety envelope requires passed map acceptance /2")
    checks = payload.get("checks")
    required_checks = {
        "static_obstacle_iou", "dynamic_obstacle_iou", "combined_obstacle_recall",
        "litter_iou", "obstacle_location_p95_m", "pair_evidence_complete",
        "timestamps_synchronized", "coordinate_frames_match", "independent_truth_sources",
        "valid_masks_present", "critical_masks_present", "minimum_valid_coverage",
        "minimum_critical_valid_coverage", "minimum_pairs", "minimum_capture_groups",
        "minimum_sessions", "minimum_routes", "minimum_obstacle_truth_pairs",
        "minimum_dynamic_truth_pairs", "minimum_litter_truth_pairs",
        "minimum_critical_obstacle_truth_pairs", "minimum_critical_obstacle_components",
        "critical_obstacle_recall", "critical_obstacle_component_recall",
        "independent_truth_artifact",
    }
    if not isinstance(checks, dict) or not required_checks.issubset(checks) or any(
        checks[name] is not True for name in required_checks
    ):
        raise ValueError("map acceptance lacks required passed safety checks")
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        raise ValueError("map acceptance gates are missing")
    for name, required in MAP_ACCEPTANCE_FIXED_THRESHOLDS.items():
        value = gates.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isclose(float(value), required, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(f"map acceptance changes fixed threshold: {name}")
    for name, required in MAP_ACCEPTANCE_LIMITS.items():
        value = gates.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"map acceptance gate is invalid: {name}")
        if name.startswith("maximum_"):
            if float(value) > required:
                raise ValueError(f"map acceptance weakens maximum gate: {name}")
        elif float(value) < required:
            raise ValueError(f"map acceptance weakens minimum gate: {name}")
    acceptance_id = payload.get("acceptance_id")
    if not is_sha256(acceptance_id) or acceptance_id != canonical_sha256({
        key: value for key, value in payload.items() if key != "acceptance_id"
    }):
        raise ValueError("map acceptance content ID is invalid")
    return payload


@dataclass(frozen=True)
class MapEvaluationPair:
    truth: SemanticOccupancyGrid
    prediction: SemanticOccupancyGrid
    pair_id: str = ""
    valid_mask: np.ndarray | None = None
    critical_mask: np.ndarray | None = None
    truth_timestamp_s: float | None = None
    prediction_timestamp_s: float | None = None
    capture_group: str = ""
    capture_session: str = ""
    capture_route: str = ""
    truth_frame_id: str = ""
    prediction_frame_id: str = ""
    truth_source: str = ""


def mask_counts(
    truth: np.ndarray,
    prediction: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[int, int, int]:
    valid = np.ones_like(truth, dtype=bool) if valid_mask is None else valid_mask
    return (
        int(np.count_nonzero(valid & truth & prediction)),
        int(np.count_nonzero(valid & ~truth & prediction)),
        int(np.count_nonzero(valid & truth & ~prediction)),
    )


def metrics_from_counts(counts: tuple[int, int, int] | list[int]) -> dict[str, float | int]:
    tp, fp, fn = (int(value) for value in counts)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp_cells": tp, "fp_cells": fp, "fn_cells": fn, "precision": precision, "recall": recall, "iou": iou, "f1": f1}


def distance_to_mask(target: np.ndarray) -> np.ndarray:
    """Eight-connected multi-source distance in grid-cell units."""
    rows, cols = target.shape
    distances = np.full((rows, cols), np.inf, dtype=np.float64)
    heap: list[tuple[float, int, int]] = []
    for row, col in np.argwhere(target):
        distances[row, col] = 0.0
        heap.append((0.0, int(row), int(col)))
    heapq.heapify(heap)
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    )
    while heap:
        distance, row, col = heapq.heappop(heap)
        if distance != distances[row, col]:
            continue
        for dr, dc, cost in neighbors:
            nr, nc = row + dr, col + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            candidate = distance + cost
            if candidate < distances[nr, nc]:
                distances[nr, nc] = candidate
                heapq.heappush(heap, (candidate, nr, nc))
    return distances


def _summarize_distance_values(values: np.ndarray, source_count: int) -> dict[str, Any]:
    if source_count == 0:
        return {"source_cells": 0, "p50_m": 0.0, "p95_m": 0.0, "maximum_m": 0.0}
    if not len(values):
        return {"source_cells": source_count, "p50_m": None, "p95_m": None, "maximum_m": None}
    return {
        "source_cells": source_count,
        "p50_m": float(np.percentile(values, 50)),
        "p95_m": float(np.percentile(values, 95)),
        "maximum_m": float(np.max(values)),
    }


def directed_distance_summary(source: np.ndarray, target: np.ndarray, resolution_m: float) -> dict[str, Any]:
    count = int(np.count_nonzero(source))
    if count == 0:
        return _summarize_distance_values(np.asarray([]), 0)
    if not np.any(target):
        return _summarize_distance_values(np.asarray([]), count)
    distances = distance_to_mask(target)[source] * resolution_m
    return _summarize_distance_values(distances, count)


def component_detection_counts(
    truth: np.ndarray,
    prediction: np.ndarray,
    maximum_match_distance_cells: float,
) -> tuple[int, int]:
    """Count eight-connected truth components with any prediction within tolerance."""
    if maximum_match_distance_cells < 0.0 or not math.isfinite(maximum_match_distance_cells):
        raise ValueError("maximum component match distance must be finite and nonnegative")
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if truth.shape != prediction.shape:
        raise ValueError("component truth/prediction shapes differ")
    distances = distance_to_mask(prediction) if np.any(prediction) else None
    visited = np.zeros_like(truth, dtype=bool)
    components = detected = 0
    rows, cols = truth.shape
    for start_row, start_col in np.argwhere(truth):
        row, col = int(start_row), int(start_col)
        if visited[row, col]:
            continue
        components += 1
        stack = [(row, col)]
        visited[row, col] = True
        hit = False
        while stack:
            current_row, current_col = stack.pop()
            if distances is not None and distances[current_row, current_col] <= maximum_match_distance_cells:
                hit = True
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    if delta_row == 0 and delta_col == 0:
                        continue
                    neighbor_row = current_row + delta_row
                    neighbor_col = current_col + delta_col
                    if (
                        0 <= neighbor_row < rows
                        and 0 <= neighbor_col < cols
                        and truth[neighbor_row, neighbor_col]
                        and not visited[neighbor_row, neighbor_col]
                    ):
                        visited[neighbor_row, neighbor_col] = True
                        stack.append((neighbor_row, neighbor_col))
        detected += int(hit)
    return components, detected


def assert_same_geometry(truth: SemanticOccupancyGrid, prediction: SemanticOccupancyGrid) -> None:
    left, right = truth.config, prediction.config
    values = ("width_m", "height_m", "resolution_m", "origin_x_m", "origin_y_m")
    mismatched = [name for name in values if not math.isclose(float(getattr(left, name)), float(getattr(right, name)), rel_tol=0.0, abs_tol=1e-9)]
    if truth.static_log_odds.shape != prediction.static_log_odds.shape:
        mismatched.append("shape")
    if mismatched:
        raise ValueError(f"truth/prediction grid geometry differs: {sorted(set(mismatched))}")


def grid_masks(grid: SemanticOccupancyGrid, obstacle_probability: float, litter_score: float) -> dict[str, np.ndarray]:
    static = grid.probabilities(False) >= obstacle_probability
    dynamic = grid.probabilities(True) >= obstacle_probability
    return {
        "static_obstacle": static,
        "dynamic_obstacle": dynamic,
        "combined_obstacle": static | dynamic,
        "litter": grid.litter_score >= litter_score,
    }


def evaluate_map_pairs(
    pairs: list[tuple[SemanticOccupancyGrid, SemanticOccupancyGrid] | MapEvaluationPair],
    *,
    truth_obstacle_probability: float = 0.62,
    prediction_obstacle_probability: float = 0.62,
    truth_litter_score: float = 0.40,
    prediction_litter_score: float = 0.40,
    minimum_static_iou: float = 0.70,
    minimum_dynamic_iou: float = 0.60,
    minimum_combined_recall: float = 0.90,
    minimum_litter_iou: float = 0.50,
    maximum_obstacle_p95_error_m: float = 0.20,
    require_pair_evidence: bool = False,
    maximum_timestamp_delta_s: float = 0.05,
    minimum_pairs: int = 1,
    minimum_capture_groups: int = 0,
    minimum_sessions: int = 0,
    minimum_routes: int = 0,
    minimum_valid_coverage: float = 0.0,
    minimum_obstacle_truth_pairs: int = 0,
    minimum_dynamic_truth_pairs: int = 0,
    minimum_litter_truth_pairs: int = 0,
    minimum_critical_obstacle_recall: float = 0.98,
    minimum_critical_component_recall: float = 0.95,
    maximum_critical_component_match_error_m: float = 0.20,
    minimum_critical_valid_coverage: float = 0.0,
    minimum_critical_obstacle_truth_pairs: int = 0,
    minimum_critical_obstacle_components: int = 0,
) -> dict[str, Any]:
    if not pairs:
        raise ValueError("at least one truth/prediction map pair is required")
    if maximum_timestamp_delta_s < 0.0:
        raise ValueError("maximum_timestamp_delta_s must be nonnegative")
    if not 0.0 <= minimum_valid_coverage <= 1.0:
        raise ValueError("minimum_valid_coverage must be between zero and one")
    for name, value in (
        ("minimum_critical_obstacle_recall", minimum_critical_obstacle_recall),
        ("minimum_critical_component_recall", minimum_critical_component_recall),
        ("minimum_critical_valid_coverage", minimum_critical_valid_coverage),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between zero and one")
    if maximum_critical_component_match_error_m < 0.0:
        raise ValueError("maximum critical component match error must be nonnegative")
    minimum_counts = (
        minimum_pairs,
        minimum_capture_groups,
        minimum_sessions,
        minimum_routes,
        minimum_obstacle_truth_pairs,
        minimum_dynamic_truth_pairs,
        minimum_litter_truth_pairs,
        minimum_critical_obstacle_truth_pairs,
        minimum_critical_obstacle_components,
    )
    if any(value < 0 for value in minimum_counts):
        raise ValueError("minimum map evidence counts must be nonnegative")
    normalized_pairs = [
        row if isinstance(row, MapEvaluationPair) else MapEvaluationPair(row[0], row[1], pair_id=f"legacy-{index}")
        for index, row in enumerate(pairs)
    ]
    pair_ids = [row.pair_id for row in normalized_pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("map evaluation pair_id values must be unique")
    totals = {name: [0, 0, 0] for name in ("static_obstacle", "dynamic_obstacle", "combined_obstacle", "litter")}
    critical_totals = [0, 0, 0]
    prediction_to_truth: list[float] = []
    truth_to_prediction: list[float] = []
    pair_reports: list[dict[str, Any]] = []
    capture_groups: set[str] = set()
    sessions: set[str] = set()
    routes: set[str] = set()
    evidence_complete = True
    timestamps_synchronized = True
    coordinate_frames_match = True
    truth_sources_independent = True
    valid_masks_present = True
    critical_masks_present = True
    valid_coverage_passes = True
    critical_coverage_passes = True
    obstacle_truth_pairs = 0
    dynamic_truth_pairs = 0
    litter_truth_pairs = 0
    critical_obstacle_truth_pairs = 0
    critical_obstacle_components = 0
    detected_critical_obstacle_components = 0
    for index, pair in enumerate(normalized_pairs):
        truth, prediction = pair.truth, pair.prediction
        assert_same_geometry(truth, prediction)
        if pair.valid_mask is None:
            valid_mask = np.ones_like(truth.static_log_odds, dtype=bool)
            valid_masks_present = False
        else:
            valid_mask = np.asarray(pair.valid_mask)
            if valid_mask.shape != truth.static_log_odds.shape:
                raise ValueError(f"pair {pair.pair_id} valid mask shape differs from grid")
            if valid_mask.dtype != np.bool_:
                if not np.all(np.isin(valid_mask, (0, 1))):
                    raise ValueError(f"pair {pair.pair_id} valid mask must contain only zero/one")
                valid_mask = valid_mask.astype(bool)
        valid_cells = int(np.count_nonzero(valid_mask))
        valid_coverage = valid_cells / valid_mask.size
        valid_coverage_passes &= valid_coverage >= minimum_valid_coverage
        if pair.critical_mask is None:
            critical_mask = np.zeros_like(valid_mask, dtype=bool)
            critical_masks_present = False
        else:
            critical_mask = np.asarray(pair.critical_mask)
            if critical_mask.shape != truth.static_log_odds.shape:
                raise ValueError(f"pair {pair.pair_id} critical mask shape differs from grid")
            if critical_mask.dtype != np.bool_:
                if not np.all(np.isin(critical_mask, (0, 1))):
                    raise ValueError(f"pair {pair.pair_id} critical mask must contain only zero/one")
                critical_mask = critical_mask.astype(bool)
            if np.any(critical_mask & ~valid_mask):
                raise ValueError(f"pair {pair.pair_id} critical mask extends outside valid truth coverage")
        critical_cells = int(np.count_nonzero(critical_mask))
        critical_valid_coverage = critical_cells / valid_cells if valid_cells else 0.0
        critical_coverage_passes &= critical_valid_coverage >= minimum_critical_valid_coverage
        metadata_values = (
            pair.pair_id,
            pair.capture_group,
            pair.capture_session,
            pair.capture_route,
            pair.truth_frame_id,
            pair.prediction_frame_id,
            pair.truth_source,
        )
        timestamp_complete = pair.truth_timestamp_s is not None and pair.prediction_timestamp_s is not None
        evidence_complete &= all(str(value).strip() for value in metadata_values) and timestamp_complete
        if timestamp_complete:
            timestamp_delta_s = abs(float(pair.truth_timestamp_s) - float(pair.prediction_timestamp_s))
            if not math.isfinite(timestamp_delta_s):
                raise ValueError(f"pair {pair.pair_id} has non-finite timestamps")
            timestamps_synchronized &= timestamp_delta_s <= maximum_timestamp_delta_s
        else:
            timestamp_delta_s = None
            timestamps_synchronized = False
        frame_match = bool(pair.truth_frame_id) and pair.truth_frame_id == pair.prediction_frame_id
        coordinate_frames_match &= frame_match
        truth_sources_independent &= pair.truth_source.strip().lower() not in {
            "prediction",
            "vision_prediction",
            "model_under_test",
            "same_pipeline",
        }
        if pair.capture_group:
            capture_groups.add(pair.capture_group)
        if pair.capture_session:
            sessions.add(pair.capture_session)
        if pair.capture_route:
            routes.add(pair.capture_route)
        truth_masks = grid_masks(truth, truth_obstacle_probability, truth_litter_score)
        prediction_masks = grid_masks(prediction, prediction_obstacle_probability, prediction_litter_score)
        truth_masks = {name: mask & valid_mask for name, mask in truth_masks.items()}
        prediction_masks = {name: mask & valid_mask for name, mask in prediction_masks.items()}
        obstacle_truth_pairs += int(np.any(truth_masks["combined_obstacle"]))
        dynamic_truth_pairs += int(np.any(truth_masks["dynamic_obstacle"]))
        litter_truth_pairs += int(np.any(truth_masks["litter"]))
        critical_truth = truth_masks["combined_obstacle"] & critical_mask
        critical_prediction = prediction_masks["combined_obstacle"] & critical_mask
        critical_obstacle_truth_pairs += int(np.any(critical_truth))
        critical_counts = mask_counts(critical_truth, critical_prediction, critical_mask)
        for position, value in enumerate(critical_counts):
            critical_totals[position] += value
        component_count, detected_component_count = component_detection_counts(
            critical_truth,
            prediction_masks["combined_obstacle"],
            maximum_critical_component_match_error_m / truth.config.resolution_m,
        )
        critical_obstacle_components += component_count
        detected_critical_obstacle_components += detected_component_count
        metrics: dict[str, Any] = {}
        for name in totals:
            counts = mask_counts(truth_masks[name], prediction_masks[name], valid_mask)
            for position, value in enumerate(counts):
                totals[name][position] += value
            metrics[name] = metrics_from_counts(counts)
        resolution = truth.config.resolution_m
        prediction_mask = prediction_masks["combined_obstacle"]
        truth_mask = truth_masks["combined_obstacle"]
        forward_values = (
            distance_to_mask(truth_mask)[prediction_mask] * resolution
            if np.any(prediction_mask) and np.any(truth_mask) else np.asarray([])
        )
        reverse_values = (
            distance_to_mask(prediction_mask)[truth_mask] * resolution
            if np.any(truth_mask) and np.any(prediction_mask) else np.asarray([])
        )
        forward = _summarize_distance_values(forward_values, int(np.count_nonzero(prediction_mask)))
        reverse = _summarize_distance_values(reverse_values, int(np.count_nonzero(truth_mask)))
        prediction_to_truth.extend(forward_values.tolist())
        truth_to_prediction.extend(reverse_values.tolist())
        pair_reports.append(
            {
                "index": index,
                "pair_id": pair.pair_id,
                "capture_group": pair.capture_group or None,
                "capture_session": pair.capture_session or None,
                "capture_route": pair.capture_route or None,
                "truth_frame_id": pair.truth_frame_id or None,
                "prediction_frame_id": pair.prediction_frame_id or None,
                "truth_source": pair.truth_source or None,
                "timestamp_delta_s": timestamp_delta_s,
                "valid_mask_present": pair.valid_mask is not None,
                "valid_cells": valid_cells,
                "valid_coverage": valid_coverage,
                "critical_mask_present": pair.critical_mask is not None,
                "critical_cells": critical_cells,
                "critical_valid_coverage": critical_valid_coverage,
                "critical_obstacle": {
                    **metrics_from_counts(critical_counts),
                    "truth_components": component_count,
                    "detected_components": detected_component_count,
                    "component_recall": (
                        detected_component_count / component_count if component_count else 1.0
                    ),
                },
                "truth_cells": {name: int(np.count_nonzero(mask)) for name, mask in truth_masks.items()},
                "metrics": metrics,
                "prediction_to_truth": forward,
                "truth_to_prediction": reverse,
            }
        )

    aggregate = {name: metrics_from_counts(counts) for name, counts in totals.items()}
    critical_aggregate = metrics_from_counts(critical_totals)
    critical_component_recall = (
        detected_critical_obstacle_components / critical_obstacle_components
        if critical_obstacle_components else 0.0
    )
    symmetric_distances = prediction_to_truth + truth_to_prediction
    location = {
        "prediction_to_truth_p95_m": float(np.percentile(prediction_to_truth, 95)) if prediction_to_truth else None,
        "truth_to_prediction_p95_m": float(np.percentile(truth_to_prediction, 95)) if truth_to_prediction else None,
        "symmetric_p95_m": float(np.percentile(symmetric_distances, 95)) if symmetric_distances else None,
        "symmetric_maximum_m": float(max(symmetric_distances)) if symmetric_distances else None,
    }
    checks = {
        "static_obstacle_iou": aggregate["static_obstacle"]["iou"] >= minimum_static_iou,
        "dynamic_obstacle_iou": aggregate["dynamic_obstacle"]["iou"] >= minimum_dynamic_iou,
        "combined_obstacle_recall": aggregate["combined_obstacle"]["recall"] >= minimum_combined_recall,
        "litter_iou": aggregate["litter"]["iou"] >= minimum_litter_iou,
        "obstacle_location_p95_m": location["symmetric_p95_m"] is not None and location["symmetric_p95_m"] <= maximum_obstacle_p95_error_m,
    }
    if require_pair_evidence:
        checks.update(
            {
                "pair_evidence_complete": evidence_complete,
                "timestamps_synchronized": timestamps_synchronized,
                "coordinate_frames_match": coordinate_frames_match,
                "independent_truth_sources": truth_sources_independent,
                "valid_masks_present": valid_masks_present,
                "critical_masks_present": critical_masks_present,
                "minimum_valid_coverage": valid_coverage_passes,
                "minimum_critical_valid_coverage": critical_coverage_passes,
                "minimum_pairs": len(normalized_pairs) >= minimum_pairs,
                "minimum_capture_groups": len(capture_groups) >= minimum_capture_groups,
                "minimum_sessions": len(sessions) >= minimum_sessions,
                "minimum_routes": len(routes) >= minimum_routes,
                "minimum_obstacle_truth_pairs": obstacle_truth_pairs >= minimum_obstacle_truth_pairs,
                "minimum_dynamic_truth_pairs": dynamic_truth_pairs >= minimum_dynamic_truth_pairs,
                "minimum_litter_truth_pairs": litter_truth_pairs >= minimum_litter_truth_pairs,
                "minimum_critical_obstacle_truth_pairs": (
                    critical_obstacle_truth_pairs >= minimum_critical_obstacle_truth_pairs
                ),
                "minimum_critical_obstacle_components": (
                    critical_obstacle_components >= minimum_critical_obstacle_components
                ),
                "critical_obstacle_recall": (
                    critical_aggregate["recall"] >= minimum_critical_obstacle_recall
                ),
                "critical_obstacle_component_recall": (
                    critical_component_recall >= minimum_critical_component_recall
                ),
            }
        )
    return {
        "schema": "sanitation-map-acceptance/2",
        "pairs": len(normalized_pairs),
        "evidence_support": {
            "required": require_pair_evidence,
            "capture_groups": len(capture_groups),
            "sessions": len(sessions),
            "routes": len(routes),
            "capture_group_ids": sorted(capture_groups),
            "session_ids": sorted(sessions),
            "route_ids": sorted(routes),
            "obstacle_truth_pairs": obstacle_truth_pairs,
            "dynamic_truth_pairs": dynamic_truth_pairs,
            "litter_truth_pairs": litter_truth_pairs,
            "critical_obstacle_truth_pairs": critical_obstacle_truth_pairs,
            "critical_obstacle_components": critical_obstacle_components,
            "detected_critical_obstacle_components": detected_critical_obstacle_components,
            "maximum_timestamp_delta_s": maximum_timestamp_delta_s,
            "minimum_pairs": minimum_pairs,
            "minimum_capture_groups": minimum_capture_groups,
            "minimum_sessions": minimum_sessions,
            "minimum_routes": minimum_routes,
            "minimum_valid_coverage": minimum_valid_coverage,
            "minimum_obstacle_truth_pairs": minimum_obstacle_truth_pairs,
            "minimum_dynamic_truth_pairs": minimum_dynamic_truth_pairs,
            "minimum_litter_truth_pairs": minimum_litter_truth_pairs,
            "minimum_critical_obstacle_recall": minimum_critical_obstacle_recall,
            "minimum_critical_component_recall": minimum_critical_component_recall,
            "maximum_critical_component_match_error_m": maximum_critical_component_match_error_m,
            "minimum_critical_valid_coverage": minimum_critical_valid_coverage,
            "minimum_critical_obstacle_truth_pairs": minimum_critical_obstacle_truth_pairs,
            "minimum_critical_obstacle_components": minimum_critical_obstacle_components,
        },
        "aggregate": aggregate,
        "critical_obstacle": {
            **critical_aggregate,
            "truth_components": critical_obstacle_components,
            "detected_components": detected_critical_obstacle_components,
            "component_recall": critical_component_recall,
        },
        "obstacle_location_error": location,
        "checks": checks,
        "passed": all(checks.values()),
        "pair_reports": pair_reports,
        "scope": "Compares synchronized local semantic grids. Global 20,000 m2 SLAM ATE/RPE and physical collision safety are separate acceptance items.",
    }
