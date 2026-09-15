from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

from .ground_localizer import GroundCalibration


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build_cleaner_ground_calibration(
    report_path: str | Path,
    published_camera_path: str | Path,
    *,
    source_name: str,
) -> dict[str, Any]:
    report_file = Path(report_path).resolve()
    camera_file = Path(published_camera_path).resolve()
    report_bytes = report_file.read_bytes()
    report = json.loads(report_bytes.decode("utf-8"))
    camera = json.loads(camera_file.read_text(encoding="utf-8"))
    if not source_name.strip():
        raise ValueError("source_name must be non-empty")
    if not isinstance(report, dict) or report.get("schema") != "sanitation-camera-ground-calibration/1":
        raise ValueError("unsupported source calibration report schema")
    if report.get("qualified") is not True:
        raise ValueError("source calibration report is not qualified")
    if report.get("evidence_scope") != "target_vehicle":
        raise ValueError("only target_vehicle calibration evidence may be published")
    checks = report.get("checks")
    if not isinstance(checks, dict) or not checks or any(value is not True for value in checks.values()):
        raise ValueError("source calibration quality checks are incomplete or failed")
    if not isinstance(camera, dict):
        raise ValueError("published camera must be a JSON object")
    lineage = camera.get("_calibration")
    if not isinstance(lineage, dict):
        raise ValueError("published camera lacks calibration lineage")
    actual_report_sha = _sha256_bytes(report_bytes)
    if (
        lineage.get("schema") != report["schema"]
        or lineage.get("qualified") is not True
        or lineage.get("evidence_scope") != "target_vehicle"
        or lineage.get("report_sha256") != actual_report_sha
    ):
        raise ValueError("published camera does not bind the source report hash and scope")
    camera_payload = {key: value for key, value in camera.items() if key != "_calibration"}
    if camera_payload != report.get("camera"):
        raise ValueError("published camera parameters differ from the qualified report")
    if (
        "rotation_camera_to_vehicle" not in camera_payload
        or "translation_camera_to_vehicle_m" not in camera_payload
    ):
        raise ValueError("target camera publication requires full calibrated extrinsics")
    validation = report.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("source report lacks independent validation metrics")
    points = validation.get("point_results")
    ground_metrics = validation.get("ground_error_m")
    if not isinstance(points, list) or len(points) < 4 or not isinstance(ground_metrics, dict):
        raise ValueError("source report has too few independent validation points")
    errors = []
    for row in points:
        try:
            error = float(row["ground_error_m"])
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("validation point has no finite ground error") from exc
        if not math.isfinite(error) or error < 0.0:
            raise ValueError("validation ground errors must be finite and nonnegative")
        errors.append(error)
    p95 = float(ground_metrics.get("p95", math.nan))
    maximum = float(ground_metrics.get("maximum", math.nan))
    if not math.isfinite(p95) or not math.isfinite(maximum):
        raise ValueError("validation summary has non-finite ground errors")
    if not math.isclose(maximum, max(errors), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("validation maximum does not match point-level evidence")
    return {
        "protocol": "cleaner.camera-ground-calibration/1.0",
        "source_name": f"{source_name.strip()}|report_sha256={actual_report_sha}",
        "camera": camera_payload,
        "ground_plane": {
            "normal_vehicle_xyz": [0.0, 0.0, 1.0],
            "offset_m": 0.0,
            # This is the explicit plane used to create the ground control
            # points.  Validation P95 is applied separately by the localizer;
            # reducing both values would double-count the same error.
            "confidence": 1.0,
            "source": "target_vehicle_flat_ground_control_points",
        },
        "validation": {
            "mean_error_m": float(statistics.fmean(errors)),
            "p95_error_m": p95,
            "max_error_m": maximum,
            "independent_points": len(errors),
        },
    }


def publish_cleaner_ground_calibration(
    report_path: str | Path,
    published_camera_path: str | Path,
    output_path: str | Path,
    *,
    source_name: str,
) -> GroundCalibration:
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite calibration: {output}")
    payload = build_cleaner_ground_calibration(
        report_path, published_camera_path, source_name=source_name
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing to overwrite temporary calibration: {temporary}")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        calibration = GroundCalibration.from_file(temporary)
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return GroundCalibration.from_file(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish a target-vehicle calibration for strict cleaner-vision loading"
    )
    parser.add_argument("--report", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-name", required=True)
    args = parser.parse_args()
    calibration = publish_cleaner_ground_calibration(
        args.report, args.camera, args.output, source_name=args.source_name
    )
    print(json.dumps({
        "status": "published",
        "output": str(Path(args.output).resolve()),
        "sha256": calibration.source_sha256,
        "p95_error_m": calibration.validation_p95_error_m,
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
