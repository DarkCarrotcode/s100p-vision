from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.camera_calibration import calibrate_ground_extrinsics, parse_ground_point
from sanitation_vision.geometry import CameraModel
from tools.prepare_vehicle_video import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate full camera-to-vehicle extrinsics from undistorted ground control points"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="Calibration and independent-validation report")
    parser.add_argument("--camera-output", required=True, help="Written only when every quality gate passes")
    parser.add_argument("--minimum-calibration-points", type=int, default=8)
    parser.add_argument("--minimum-validation-points", type=int, default=4)
    parser.add_argument("--maximum-validation-pixel-p95", type=float, default=3.0)
    parser.add_argument("--maximum-validation-ground-rmse-m", type=float, default=0.10)
    parser.add_argument("--maximum-validation-ground-p95-m", type=float, default=0.20)
    parser.add_argument("--ransac-reprojection-threshold-px", type=float, default=3.0)
    parser.add_argument("--minimum-inlier-fraction", type=float, default=0.75)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output = Path(args.output).resolve()
    camera_output = Path(args.camera_output).resolve()
    if output == camera_output:
        raise ValueError("report output and camera output must be different files")
    if output.exists() or camera_output.exists():
        raise FileExistsError(
            "calibration outputs are immutable; choose new versioned report and camera paths"
        )
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    intrinsics = CameraModel.from_dict(payload["camera_intrinsics"])
    report = calibrate_ground_extrinsics(
        intrinsics,
        [parse_ground_point(row) for row in payload["calibration_points"]],
        [parse_ground_point(row) for row in payload["validation_points"]],
        minimum_calibration_points=args.minimum_calibration_points,
        minimum_validation_points=args.minimum_validation_points,
        maximum_validation_pixel_p95=args.maximum_validation_pixel_p95,
        maximum_validation_ground_rmse_m=args.maximum_validation_ground_rmse_m,
        maximum_validation_ground_p95_m=args.maximum_validation_ground_p95_m,
        ransac_reprojection_threshold_px=args.ransac_reprojection_threshold_px,
        minimum_inlier_fraction=args.minimum_inlier_fraction,
    )
    report["input"] = str(input_path)
    report["input_sha256"] = sha256_file(input_path)
    report["evidence_scope"] = str(payload.get("evidence_scope", "unspecified"))
    output.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
    with output.open("xb") as stream:
        stream.write(report_bytes)
    if report["qualified"]:
        camera_output.parent.mkdir(parents=True, exist_ok=True)
        published_camera = dict(report["camera"])
        published_camera["_calibration"] = {
            "schema": report["schema"],
            "qualified": True,
            "input_sha256": report["input_sha256"],
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "report": str(output),
            "evidence_scope": report["evidence_scope"],
        }
        with camera_output.open("x", encoding="utf-8") as stream:
            json.dump(published_camera, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["qualified"] else 2)


if __name__ == "__main__":
    main()
