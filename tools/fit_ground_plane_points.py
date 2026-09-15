from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from sanitation_vision.ground_plane_estimation import (
    GroundPlaneEstimatorConfig,
    estimate_ground_plane,
)


def _load_points(path: Path) -> tuple[np.ndarray, float | None]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            if "points_vehicle_xyz" not in payload:
                raise ValueError("NPZ must contain points_vehicle_xyz")
            timestamp = (
                float(np.asarray(payload["timestamp_s"]).reshape(-1)[0])
                if "timestamp_s" in payload
                else None
            )
            return np.asarray(payload["points_vehicle_xyz"], dtype=np.float64), timestamp
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("points_vehicle_xyz") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("JSON must be a point list or contain points_vehicle_xyz")
    timestamp = float(payload["timestamp_s"]) if isinstance(payload, dict) and "timestamp_s" in payload else None
    return np.asarray(rows, dtype=np.float64), timestamp


def main() -> None:
    defaults = GroundPlaneEstimatorConfig()
    parser = argparse.ArgumentParser(description="Fit and qualify a vehicle-frame local road plane")
    parser.add_argument("--input", required=True, help="JSON or NPZ containing points_vehicle_xyz")
    parser.add_argument("--output", required=True, help="New immutable JSON report")
    parser.add_argument("--timestamp-s", type=float, help="Override the input timestamp")
    parser.add_argument("--evidence-scope", choices=("synthetic", "lab", "target_vehicle"), required=True)
    parser.add_argument("--min-forward-m", type=float, default=defaults.minimum_forward_m)
    parser.add_argument("--max-forward-m", type=float, default=defaults.maximum_forward_m)
    parser.add_argument("--max-abs-lateral-m", type=float, default=defaults.maximum_abs_lateral_m)
    parser.add_argument("--max-abs-vertical-m", type=float, default=defaults.maximum_abs_vertical_m)
    parser.add_argument("--min-points", type=int, default=defaults.minimum_points)
    parser.add_argument("--min-inliers", type=int, default=defaults.minimum_inliers)
    parser.add_argument("--ransac-iterations", type=int, default=defaults.ransac_iterations)
    parser.add_argument("--inlier-distance-m", type=float, default=defaults.inlier_distance_m)
    parser.add_argument("--min-inlier-ratio", type=float, default=defaults.minimum_inlier_ratio)
    parser.add_argument("--max-rmse-m", type=float, default=defaults.maximum_rmse_m)
    parser.add_argument("--max-p95-residual-m", type=float, default=defaults.maximum_p95_residual_m)
    parser.add_argument("--min-forward-span-m", type=float, default=defaults.minimum_forward_span_m)
    parser.add_argument("--min-lateral-span-m", type=float, default=defaults.minimum_lateral_span_m)
    parser.add_argument("--max-tilt-deg", type=float, default=defaults.maximum_tilt_deg)
    parser.add_argument("--max-abs-offset-m", type=float, default=defaults.maximum_abs_offset_m)
    parser.add_argument("--min-confidence", type=float, default=defaults.minimum_confidence)
    parser.add_argument("--random-seed", type=int, default=defaults.random_seed)
    parser.add_argument("--source", default=defaults.source)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError("ground-plane fit reports are immutable; choose a new output path")
    points, input_timestamp = _load_points(input_path)
    timestamp = args.timestamp_s if args.timestamp_s is not None else input_timestamp
    if timestamp is None:
        raise ValueError("timestamp_s is required in the input or on the command line")
    config = GroundPlaneEstimatorConfig(
        minimum_forward_m=args.min_forward_m,
        maximum_forward_m=args.max_forward_m,
        maximum_abs_lateral_m=args.max_abs_lateral_m,
        maximum_abs_vertical_m=args.max_abs_vertical_m,
        minimum_points=args.min_points,
        minimum_inliers=args.min_inliers,
        ransac_iterations=args.ransac_iterations,
        inlier_distance_m=args.inlier_distance_m,
        minimum_inlier_ratio=args.min_inlier_ratio,
        maximum_rmse_m=args.max_rmse_m,
        maximum_p95_residual_m=args.max_p95_residual_m,
        minimum_forward_span_m=args.min_forward_span_m,
        minimum_lateral_span_m=args.min_lateral_span_m,
        maximum_tilt_deg=args.max_tilt_deg,
        maximum_abs_offset_m=args.max_abs_offset_m,
        minimum_confidence=args.min_confidence,
        random_seed=args.random_seed,
        source=args.source,
    )
    estimate = estimate_ground_plane(points, config)
    payload = {
        "schema": "sanitation-ground-plane-fit-report/1",
        "evidence_scope": args.evidence_scope,
        "input": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "timestamp_s": float(timestamp),
        "config": config.__dict__,
        "estimate": estimate.to_dict(),
        "ground_plane_sample": (
            None
            if estimate.plane is None
            else {"timestamp_s": float(timestamp), **estimate.plane.to_dict()}
        ),
        "passed": estimate.qualified,
        "scope": (
            "A qualified fit proves only this point cloud passed geometric gates; deployment "
            "accuracy still requires synchronized target-vehicle ground truth across road conditions."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 2)


if __name__ == "__main__":
    main()
