from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from sanitation_vision.map_evaluation import MapEvaluationPair, evaluate_map_pairs
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from tools.evaluate_map_accuracy import PAIR_MANIFEST_SCHEMA, load_pair_manifest
from tools.prepare_vehicle_video import sha256_file


def grid() -> SemanticOccupancyGrid:
    result = SemanticOccupancyGrid(
        GridConfig(width_m=4, height_m=4, resolution_m=0.1, origin_x_m=0, origin_y_m=0)
    )
    result.static_log_odds[10:14, 10:14] = 4
    result.dynamic_log_odds[20:23, 20:23] = 4
    result.litter_score[28:31, 15:18] = 1
    return result


def evaluate(pairs: list[MapEvaluationPair]) -> dict:
    return evaluate_map_pairs(
        pairs,
        require_pair_evidence=True,
        maximum_timestamp_delta_s=0.05,
        minimum_pairs=6,
        minimum_capture_groups=3,
        minimum_sessions=3,
        minimum_routes=3,
        minimum_valid_coverage=0.50,
        minimum_obstacle_truth_pairs=6,
        minimum_dynamic_truth_pairs=6,
        minimum_litter_truth_pairs=6,
        minimum_critical_valid_coverage=0.10,
        minimum_critical_obstacle_truth_pairs=6,
        minimum_critical_obstacle_components=6,
    )


def main() -> None:
    output = Path("output/map_evidence_demo_v2").resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite map evidence demo: {output}")
    output.mkdir(parents=True)
    manifest_rows = []
    for index in range(6):
        truth = grid()
        prediction = grid()
        # This is deliberately outside independently observed truth coverage.
        prediction.static_log_odds[0, 0] = 4
        truth_path = output / f"truth_{index:02d}.npz"
        prediction_path = output / f"prediction_{index:02d}.npz"
        valid_path = output / f"valid_{index:02d}.npy"
        critical_path = output / f"critical_{index:02d}.npy"
        truth.save(str(truth_path))
        prediction.save(str(prediction_path))
        valid = np.zeros((40, 40), dtype=np.uint8)
        valid[4:36, 4:36] = 1
        np.save(valid_path, valid)
        critical = np.zeros((40, 40), dtype=np.uint8)
        critical[8:24, 8:24] = 1
        np.save(critical_path, critical)
        source = index % 3 + 1
        manifest_rows.append(
            {
                "pair_id": f"pair-{index:02d}",
                "truth_grid": truth_path.name,
                "prediction_grid": prediction_path.name,
                "valid_mask": valid_path.name,
                "critical_mask": critical_path.name,
                "truth_timestamp_s": float(index),
                "prediction_timestamp_s": float(index) + 0.02,
                "capture_group": f"video-{source}",
                "capture_session": f"day-{source}",
                "capture_route": f"route-{source}",
                "truth_frame_id": "local-map",
                "prediction_frame_id": "local-map",
                "truth_source": "survey_lidar_manual",
            }
        )
    manifest_path = output / "pair_manifest.json"
    manifest_path.write_text(
        json.dumps({"schema": PAIR_MANIFEST_SCHEMA, "pairs": manifest_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pairs, inputs = load_pair_manifest(manifest_path)
    safe = evaluate(pairs)
    timestamp_fault = evaluate([replace(pairs[0], prediction_timestamp_s=0.20), *pairs[1:]])
    frame_fault = evaluate([replace(pairs[0], prediction_frame_id="wrong-map"), *pairs[1:]])
    mask_fault = evaluate([replace(pairs[0], valid_mask=None), *pairs[1:]])
    critical_mask_fault = evaluate([replace(pairs[0], critical_mask=None), *pairs[1:]])
    one_sequence = evaluate(
        [
            replace(
                pair,
                capture_group="one-video",
                capture_session="one-day",
                capture_route="one-route",
            )
            for pair in pairs
        ]
    )
    critical_truth = grid()
    critical_truth.static_log_odds[8, 23] = 4
    critical_component_fault = evaluate([
        replace(pairs[0], truth=critical_truth), *pairs[1:]
    ])
    independent_hashes = all(
        row["truth_grid_sha256"] != row["prediction_grid_sha256"]
        for row in inputs
    )
    report = {
        "schema": "sanitation-map-evidence-demo/2",
        "evidence_scope": "fixture",
        "pair_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "pairs": len(pairs),
        },
        "safe": {
            "passed": safe["passed"],
            "aggregate": safe["aggregate"],
            "evidence_support": safe["evidence_support"],
            "first_pair": safe["pair_reports"][0],
            "truth_prediction_hashes_differ": independent_hashes,
        },
        "faults": {
            "timestamp_delta_200ms": {
                "passed": timestamp_fault["passed"],
                "gate": timestamp_fault["checks"]["timestamps_synchronized"],
            },
            "coordinate_frame_mismatch": {
                "passed": frame_fault["passed"],
                "gate": frame_fault["checks"]["coordinate_frames_match"],
            },
            "missing_valid_mask": {
                "passed": mask_fault["passed"],
                "gate": mask_fault["checks"]["valid_masks_present"],
            },
            "missing_critical_mask": {
                "passed": critical_mask_fault["passed"],
                "gate": critical_mask_fault["checks"]["critical_masks_present"],
            },
            "all_pairs_from_one_sequence": {
                "passed": one_sequence["passed"],
                "combined_obstacle_iou": one_sequence["aggregate"]["combined_obstacle"]["iou"],
                "support": one_sequence["evidence_support"],
                "group_gate": one_sequence["checks"]["minimum_capture_groups"],
            },
            "small_critical_component_missed": {
                "passed": critical_component_fault["passed"],
                "overall_obstacle_recall": critical_component_fault["aggregate"]["combined_obstacle"]["recall"],
                "critical_component_recall": critical_component_fault["critical_obstacle"]["component_recall"],
                "gate": critical_component_fault["checks"]["critical_obstacle_component_recall"],
            },
        },
        "checks": {
            "safe_pair_manifest_passes": safe["passed"],
            "unknown_area_false_positive_is_excluded": safe["aggregate"]["static_obstacle"]["fp_cells"] == 0,
            "truth_and_prediction_are_separate_artifacts": independent_hashes,
            "timestamp_fault_rejected": not timestamp_fault["checks"]["timestamps_synchronized"],
            "coordinate_frame_fault_rejected": not frame_fault["checks"]["coordinate_frames_match"],
            "missing_valid_mask_rejected": not mask_fault["checks"]["valid_masks_present"],
            "missing_critical_mask_rejected": not critical_mask_fault["checks"]["critical_masks_present"],
            "single_sequence_perfect_iou_rejected": (
                one_sequence["aggregate"]["combined_obstacle"]["iou"] == 1.0
                and not one_sequence["checks"]["minimum_capture_groups"]
            ),
            "small_critical_component_miss_rejected": (
                critical_component_fault["checks"]["combined_obstacle_recall"]
                and not critical_component_fault["checks"]["critical_obstacle_component_recall"]
            ),
        },
        "scope": (
            "Deterministic map-evidence contract regression. It does not measure target-vehicle projection, "
            "localization or obstacle-map accuracy."
        ),
    }
    report["passed"] = all(report["checks"].values())
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
