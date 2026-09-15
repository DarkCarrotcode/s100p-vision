from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.map_evaluation import (
    MAP_ACCEPTANCE_LIMITS,
    MAP_ACCEPTANCE_FIXED_THRESHOLDS,
    MapEvaluationPair,
    evaluate_map_pairs,
    validate_target_map_acceptance,
)
from sanitation_vision.mapping import SemanticOccupancyGrid
from tools.prepare_vehicle_video import sha256_file


PAIR_MANIFEST_SCHEMA = "sanitation-map-evaluation-manifest/1"


def load_binary_mask(path: Path, *, array_name: str) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if array_name not in loaded.files:
                raise ValueError(f"mask NPZ has no {array_name} array: {path}")
            array = loaded[array_name]
        finally:
            loaded.close()
    else:
        array = loaded
    if array.ndim != 2:
        raise ValueError(f"valid mask must be two-dimensional: {path}")
    if not np.all(np.isin(array, (0, 1, False, True))):
        raise ValueError(f"valid mask must contain only zero/one: {path}")
    return np.asarray(array, dtype=bool)


def load_valid_mask(path: Path) -> np.ndarray:
    return load_binary_mask(path, array_name="valid_mask")


def load_critical_mask(path: Path) -> np.ndarray:
    return load_binary_mask(path, array_name="critical_mask")


def load_pair_manifest(path: Path) -> tuple[list[MapEvaluationPair], list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != PAIR_MANIFEST_SCHEMA:
        raise ValueError(f"pair manifest schema must be {PAIR_MANIFEST_SCHEMA}")
    pairs: list[MapEvaluationPair] = []
    inputs: list[dict] = []
    root = path.parent.resolve()
    for row in payload.get("pairs", []):
        resolved: dict[str, Path] = {}
        for key in ("truth_grid", "prediction_grid", "valid_mask", "critical_mask"):
            value = (root / str(row.get(key, ""))).resolve()
            try:
                value.relative_to(root)
            except ValueError as error:
                raise ValueError(f"pair {row.get('pair_id')} {key} escapes the manifest root") from error
            if not value.is_file():
                raise ValueError(f"pair {row.get('pair_id')} {key} is missing: {value}")
            resolved[key] = value
        pairs.append(
            MapEvaluationPair(
                truth=SemanticOccupancyGrid.load(str(resolved["truth_grid"])),
                prediction=SemanticOccupancyGrid.load(str(resolved["prediction_grid"])),
                pair_id=str(row.get("pair_id", "")),
                valid_mask=load_valid_mask(resolved["valid_mask"]),
                critical_mask=load_critical_mask(resolved["critical_mask"]),
                truth_timestamp_s=float(row["truth_timestamp_s"]),
                prediction_timestamp_s=float(row["prediction_timestamp_s"]),
                capture_group=str(row.get("capture_group", "")),
                capture_session=str(row.get("capture_session", "")),
                capture_route=str(row.get("capture_route", "")),
                truth_frame_id=str(row.get("truth_frame_id", "")),
                prediction_frame_id=str(row.get("prediction_frame_id", "")),
                truth_source=str(row.get("truth_source", "")),
            )
        )
        inputs.append(
            {
                "pair_id": str(row.get("pair_id", "")),
                **{
                    key: str(value)
                    for key, value in resolved.items()
                },
                **{
                    f"{key}_sha256": sha256_file(value)
                    for key, value in resolved.items()
                },
            }
        )
    if not pairs:
        raise ValueError("pair manifest contains no pairs")
    return pairs, inputs


def validate_distinct_pair_artifacts(inputs: list[dict]) -> None:
    identities = [
        tuple(row[f"{name}_sha256"] for name in (
            "truth_grid", "prediction_grid", "valid_mask", "critical_mask"
        ))
        for row in inputs
    ]
    if len(set(identities)) != len(identities):
        raise ValueError(
            "target map pairs reuse the same truth/prediction/valid/critical artifact set"
        )


def reproduce_target_map_acceptance(payload: dict) -> dict:
    """Rebuild a target map report from every hash-bound source artifact."""
    validate_target_map_acceptance(payload)
    manifest_reference = payload.get("pair_manifest")
    if not isinstance(manifest_reference, dict):
        raise ValueError("target map acceptance lacks pair manifest provenance")
    manifest_path = Path(str(manifest_reference.get("path", ""))).resolve()
    if (
        manifest_reference.get("schema") != PAIR_MANIFEST_SCHEMA
        or not manifest_path.is_file()
        or sha256_file(manifest_path) != manifest_reference.get("sha256")
    ):
        raise ValueError("target map pair manifest is missing or changed")
    pairs, inputs = load_pair_manifest(manifest_path)
    validate_distinct_pair_artifacts(inputs)
    if payload.get("inputs") != inputs:
        raise ValueError("target map input artifacts differ from pair manifest")
    gates = payload["gates"]
    reproduced = evaluate_map_pairs(
        pairs,
        truth_obstacle_probability=float(gates["truth_obstacle_probability"]),
        prediction_obstacle_probability=float(gates["prediction_obstacle_probability"]),
        truth_litter_score=float(gates["truth_litter_score"]),
        prediction_litter_score=float(gates["prediction_litter_score"]),
        minimum_static_iou=float(gates["minimum_static_iou"]),
        minimum_dynamic_iou=float(gates["minimum_dynamic_iou"]),
        minimum_combined_recall=float(gates["minimum_combined_recall"]),
        minimum_litter_iou=float(gates["minimum_litter_iou"]),
        maximum_obstacle_p95_error_m=float(gates["maximum_obstacle_p95_error_m"]),
        require_pair_evidence=True,
        maximum_timestamp_delta_s=float(gates["maximum_timestamp_delta_s"]),
        minimum_pairs=int(gates["minimum_pairs"]),
        minimum_capture_groups=int(gates["minimum_capture_groups"]),
        minimum_sessions=int(gates["minimum_sessions"]),
        minimum_routes=int(gates["minimum_routes"]),
        minimum_valid_coverage=float(gates["minimum_valid_coverage"]),
        minimum_obstacle_truth_pairs=int(gates["minimum_obstacle_truth_pairs"]),
        minimum_dynamic_truth_pairs=int(gates["minimum_dynamic_truth_pairs"]),
        minimum_litter_truth_pairs=int(gates["minimum_litter_truth_pairs"]),
        minimum_critical_obstacle_recall=float(gates["minimum_critical_obstacle_recall"]),
        minimum_critical_component_recall=float(gates["minimum_critical_component_recall"]),
        maximum_critical_component_match_error_m=float(
            gates["maximum_critical_component_match_error_m"]
        ),
        minimum_critical_valid_coverage=float(gates["minimum_critical_valid_coverage"]),
        minimum_critical_obstacle_truth_pairs=int(
            gates["minimum_critical_obstacle_truth_pairs"]
        ),
        minimum_critical_obstacle_components=int(
            gates["minimum_critical_obstacle_components"]
        ),
    )
    reproduced["checks"]["independent_truth_artifact"] = all(
        row["truth_grid_sha256"] != row["prediction_grid_sha256"] for row in inputs
    )
    reproduced["passed"] = all(reproduced["checks"].values())
    reproduced["inputs"] = inputs
    reproduced["evidence_scope"] = "target_vehicle"
    reproduced["gates"] = gates
    reproduced["pair_manifest"] = {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "schema": PAIR_MANIFEST_SCHEMA,
    }
    reproduced["acceptance_id"] = canonical_sha256(reproduced)
    if reproduced != payload:
        raise ValueError("target map acceptance differs from reproduced source evidence")
    return reproduced


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare predicted semantic grids against synchronized independent truth")
    parser.add_argument("--pair-manifest", help="Required for target_vehicle; includes grids, valid masks, time and provenance")
    parser.add_argument("--truth-grid", action="append", help="Development-only legacy input; repeat with --prediction-grid")
    parser.add_argument("--prediction-grid", action="append")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--evidence-scope", choices=("target_vehicle", "synthetic", "development"),
        default="development",
    )
    parser.add_argument("--truth-obstacle-probability", type=float, default=0.62)
    parser.add_argument("--prediction-obstacle-probability", type=float, default=0.62)
    parser.add_argument("--truth-litter-score", type=float, default=0.40)
    parser.add_argument("--prediction-litter-score", type=float, default=0.40)
    parser.add_argument("--minimum-static-iou", type=float, default=0.70)
    parser.add_argument("--minimum-dynamic-iou", type=float, default=0.60)
    parser.add_argument("--minimum-combined-recall", type=float, default=0.90)
    parser.add_argument("--minimum-litter-iou", type=float, default=0.50)
    parser.add_argument("--maximum-obstacle-p95-error-m", type=float, default=0.20)
    parser.add_argument("--maximum-timestamp-delta-s", type=float, default=0.05)
    parser.add_argument("--minimum-pairs", type=int, default=100)
    parser.add_argument("--minimum-capture-groups", type=int, default=10)
    parser.add_argument("--minimum-sessions", type=int, default=3)
    parser.add_argument("--minimum-routes", type=int, default=3)
    parser.add_argument("--minimum-valid-coverage", type=float, default=0.20)
    parser.add_argument("--minimum-obstacle-truth-pairs", type=int, default=30)
    parser.add_argument("--minimum-dynamic-truth-pairs", type=int, default=10)
    parser.add_argument("--minimum-litter-truth-pairs", type=int, default=30)
    parser.add_argument("--minimum-critical-obstacle-recall", type=float, default=0.98)
    parser.add_argument("--minimum-critical-component-recall", type=float, default=0.95)
    parser.add_argument("--maximum-critical-component-match-error-m", type=float, default=0.20)
    parser.add_argument("--minimum-critical-valid-coverage", type=float, default=0.10)
    parser.add_argument("--minimum-critical-obstacle-truth-pairs", type=int, default=30)
    parser.add_argument("--minimum-critical-obstacle-components", type=int, default=50)
    args = parser.parse_args()
    if args.evidence_scope == "target_vehicle":
        fixed = {
            "truth_obstacle_probability": args.truth_obstacle_probability,
            "prediction_obstacle_probability": args.prediction_obstacle_probability,
            "truth_litter_score": args.truth_litter_score,
            "prediction_litter_score": args.prediction_litter_score,
        }
        changed_fixed = [
            name for name, required in MAP_ACCEPTANCE_FIXED_THRESHOLDS.items()
            if abs(float(fixed[name]) - required) > 1e-12
        ]
        if changed_fixed:
            raise SystemExit(
                f"target map fixed thresholds may not be changed: {sorted(changed_fixed)}"
            )
        supplied = {
            "minimum_static_iou": args.minimum_static_iou,
            "minimum_dynamic_iou": args.minimum_dynamic_iou,
            "minimum_combined_recall": args.minimum_combined_recall,
            "minimum_litter_iou": args.minimum_litter_iou,
            "maximum_obstacle_p95_error_m": args.maximum_obstacle_p95_error_m,
            "maximum_timestamp_delta_s": args.maximum_timestamp_delta_s,
            "minimum_pairs": args.minimum_pairs,
            "minimum_capture_groups": args.minimum_capture_groups,
            "minimum_sessions": args.minimum_sessions,
            "minimum_routes": args.minimum_routes,
            "minimum_valid_coverage": args.minimum_valid_coverage,
            "minimum_obstacle_truth_pairs": args.minimum_obstacle_truth_pairs,
            "minimum_dynamic_truth_pairs": args.minimum_dynamic_truth_pairs,
            "minimum_litter_truth_pairs": args.minimum_litter_truth_pairs,
            "minimum_critical_obstacle_recall": args.minimum_critical_obstacle_recall,
            "minimum_critical_component_recall": args.minimum_critical_component_recall,
            "maximum_critical_component_match_error_m": args.maximum_critical_component_match_error_m,
            "minimum_critical_valid_coverage": args.minimum_critical_valid_coverage,
            "minimum_critical_obstacle_truth_pairs": args.minimum_critical_obstacle_truth_pairs,
            "minimum_critical_obstacle_components": args.minimum_critical_obstacle_components,
        }
        weakened = [
            name for name, required in MAP_ACCEPTANCE_LIMITS.items()
            if (
                name.startswith("maximum_") and float(supplied[name]) > required
            ) or (
                not name.startswith("maximum_") and float(supplied[name]) < required
            )
        ]
        if weakened:
            raise SystemExit(f"target map gates may not be weakened: {sorted(weakened)}")
    if args.pair_manifest:
        if args.truth_grid or args.prediction_grid:
            raise SystemExit("pair-manifest cannot be combined with truth-grid/prediction-grid")
        pair_manifest_path = Path(args.pair_manifest).resolve()
        try:
            pairs, input_rows = load_pair_manifest(pair_manifest_path)
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit(str(error)) from error
        if args.evidence_scope == "target_vehicle":
            try:
                validate_distinct_pair_artifacts(input_rows)
            except ValueError as error:
                raise SystemExit(str(error)) from error
    else:
        if args.evidence_scope == "target_vehicle":
            raise SystemExit("target_vehicle evidence requires --pair-manifest with valid masks and provenance")
        if not args.truth_grid or not args.prediction_grid:
            raise SystemExit("provide pair-manifest or matching truth-grid/prediction-grid inputs")
        if len(args.truth_grid) != len(args.prediction_grid):
            raise SystemExit("truth-grid and prediction-grid counts must match")
        truth_paths = [Path(value).resolve() for value in args.truth_grid]
        prediction_paths = [Path(value).resolve() for value in args.prediction_grid]
        input_rows = [
            {
                "truth": str(truth), "truth_sha256": sha256_file(truth),
                "prediction": str(prediction), "prediction_sha256": sha256_file(prediction),
            }
            for truth, prediction in zip(truth_paths, prediction_paths)
        ]
        pairs = [
            (SemanticOccupancyGrid.load(str(truth)), SemanticOccupancyGrid.load(str(prediction)))
            for truth, prediction in zip(truth_paths, prediction_paths)
        ]
    result = evaluate_map_pairs(
        pairs,
        truth_obstacle_probability=args.truth_obstacle_probability,
        prediction_obstacle_probability=args.prediction_obstacle_probability,
        truth_litter_score=args.truth_litter_score,
        prediction_litter_score=args.prediction_litter_score,
        minimum_static_iou=args.minimum_static_iou,
        minimum_dynamic_iou=args.minimum_dynamic_iou,
        minimum_combined_recall=args.minimum_combined_recall,
        minimum_litter_iou=args.minimum_litter_iou,
        maximum_obstacle_p95_error_m=args.maximum_obstacle_p95_error_m,
        require_pair_evidence=args.evidence_scope == "target_vehicle",
        maximum_timestamp_delta_s=args.maximum_timestamp_delta_s,
        minimum_pairs=args.minimum_pairs,
        minimum_capture_groups=args.minimum_capture_groups,
        minimum_sessions=args.minimum_sessions,
        minimum_routes=args.minimum_routes,
        minimum_valid_coverage=args.minimum_valid_coverage,
        minimum_obstacle_truth_pairs=args.minimum_obstacle_truth_pairs,
        minimum_dynamic_truth_pairs=args.minimum_dynamic_truth_pairs,
        minimum_litter_truth_pairs=args.minimum_litter_truth_pairs,
        minimum_critical_obstacle_recall=args.minimum_critical_obstacle_recall,
        minimum_critical_component_recall=args.minimum_critical_component_recall,
        maximum_critical_component_match_error_m=args.maximum_critical_component_match_error_m,
        minimum_critical_valid_coverage=args.minimum_critical_valid_coverage,
        minimum_critical_obstacle_truth_pairs=args.minimum_critical_obstacle_truth_pairs,
        minimum_critical_obstacle_components=args.minimum_critical_obstacle_components,
    )
    result["checks"]["independent_truth_artifact"] = all(
        row.get("truth_sha256", row.get("truth_grid_sha256"))
        != row.get("prediction_sha256", row.get("prediction_grid_sha256"))
        for row in input_rows
    )
    result["passed"] = all(result["checks"].values())
    result["inputs"] = input_rows
    result["evidence_scope"] = args.evidence_scope
    result["gates"] = {
        "truth_obstacle_probability": args.truth_obstacle_probability,
        "prediction_obstacle_probability": args.prediction_obstacle_probability,
        "truth_litter_score": args.truth_litter_score,
        "prediction_litter_score": args.prediction_litter_score,
        "minimum_static_iou": args.minimum_static_iou,
        "minimum_dynamic_iou": args.minimum_dynamic_iou,
        "minimum_combined_recall": args.minimum_combined_recall,
        "minimum_litter_iou": args.minimum_litter_iou,
        "maximum_obstacle_p95_error_m": args.maximum_obstacle_p95_error_m,
        "maximum_timestamp_delta_s": args.maximum_timestamp_delta_s,
        "minimum_pairs": args.minimum_pairs,
        "minimum_capture_groups": args.minimum_capture_groups,
        "minimum_sessions": args.minimum_sessions,
        "minimum_routes": args.minimum_routes,
        "minimum_valid_coverage": args.minimum_valid_coverage,
        "minimum_obstacle_truth_pairs": args.minimum_obstacle_truth_pairs,
        "minimum_dynamic_truth_pairs": args.minimum_dynamic_truth_pairs,
        "minimum_litter_truth_pairs": args.minimum_litter_truth_pairs,
        "minimum_critical_obstacle_recall": args.minimum_critical_obstacle_recall,
        "minimum_critical_component_recall": args.minimum_critical_component_recall,
        "maximum_critical_component_match_error_m": args.maximum_critical_component_match_error_m,
        "minimum_critical_valid_coverage": args.minimum_critical_valid_coverage,
        "minimum_critical_obstacle_truth_pairs": args.minimum_critical_obstacle_truth_pairs,
        "minimum_critical_obstacle_components": args.minimum_critical_obstacle_components,
    }
    if args.pair_manifest:
        result["pair_manifest"] = {
            "path": str(pair_manifest_path),
            "sha256": sha256_file(pair_manifest_path),
            "schema": PAIR_MANIFEST_SCHEMA,
        }
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing map acceptance: {output}")
    result["acceptance_id"] = canonical_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
