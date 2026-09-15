from __future__ import annotations

import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.geometry import CameraModel, GroundPlane
from sanitation_vision.ground_plane import GroundPlaneBuffer, GroundPlaneUnavailableError


def tilted_downhill(degrees: float) -> GroundPlane:
    angle = math.radians(degrees)
    return GroundPlane(
        (math.sin(angle), 0.0, math.cos(angle)),
        confidence=0.96,
        source="lidar_plane",
    )


def main() -> None:
    output = Path("output/ground_plane_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report_v1.json"
    chart_path = output / "range_error_v1.png"
    if report_path.exists() or chart_path.exists():
        raise FileExistsError("ground-plane demo outputs are immutable; choose a new version")
    camera = CameraModel(1280, 720, 820.0, 815.0, 640.0, 360.0, 1.10, 24.0, 20.0)
    planes = GroundPlaneBuffer()
    planes.add(1.00, tilted_downhill(6.0))
    planes.add(1.10, tilted_downhill(10.0))
    lookup = planes.lookup(1.05)
    truth = tilted_downhill(8.0)
    rows = []
    flat_errors = []
    compensated_errors = []
    for x_m, y_m in ((2.0, -0.5), (3.0, 0.5), (4.0, -0.8), (5.0, 0.0), (6.0, 0.8), (8.0, 0.0)):
        pixel = camera.vehicle_ground_to_pixel(x_m, y_m, truth)
        if pixel is None:
            raise RuntimeError("synthetic sloped-road point is not visible")
        flat = camera.pixel_to_vehicle_ground(*pixel)
        compensated = camera.pixel_to_vehicle_ground(*pixel, lookup.plane)
        if flat is None or compensated is None:
            raise RuntimeError("synthetic sloped-road point could not be reconstructed")
        flat_error = math.dist((x_m, y_m), flat)
        compensated_error = math.dist((x_m, y_m), compensated)
        flat_errors.append(flat_error)
        compensated_errors.append(compensated_error)
        rows.append({
            "truth_vehicle_xy_m": [x_m, y_m],
            "pixel_uv": list(pixel),
            "flat_assumption_xy_m": list(flat),
            "compensated_xy_m": list(compensated),
            "flat_error_m": flat_error,
            "compensated_error_m": compensated_error,
        })
    stale_rejected = False
    try:
        planes.lookup(1.20)
    except GroundPlaneUnavailableError:
        stale_rejected = True
    raw_imu_rejected = False
    try:
        GroundPlane(source="raw_imu").validate()
    except ValueError:
        raw_imu_rejected = True
    report = {
        "schema": "sanitation-ground-plane-demo/1",
        "evidence_scope": "synthetic",
        "true_tilt_deg": truth.tilt_deg,
        "lookup": lookup.to_dict(),
        "flat_error_m": {
            "rmse": float(np.sqrt(np.mean(np.square(flat_errors)))),
            "p95": float(np.percentile(flat_errors, 95)),
            "maximum": max(flat_errors),
        },
        "compensated_error_m": {
            "rmse": float(np.sqrt(np.mean(np.square(compensated_errors)))),
            "p95": float(np.percentile(compensated_errors, 95)),
            "maximum": max(compensated_errors),
        },
        "points": rows,
        "checks": {
            "interpolated_plane_matches_truth": abs(lookup.plane.tilt_deg - 8.0) <= 1e-9,
            "flat_bias_exceeds_half_metre": float(np.percentile(flat_errors, 95)) > 0.5,
            "compensated_p95_below_one_mm": float(np.percentile(compensated_errors, 95)) < 0.001,
            "stale_plane_rejected": stale_rejected,
            "raw_imu_rejected": raw_imu_rejected,
        },
        "scope": "Synthetic downhill plane; validates geometry and synchronization only, not target-vehicle road-plane estimation.",
    }
    report["passed"] = all(report["checks"].values())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    width, height = 960, 560
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin = 70
    maximum = max(flat_errors) * 1.1
    draw.line((margin, height - margin, width - margin, height - margin), fill="black", width=2)
    draw.line((margin, margin, margin, height - margin), fill="black", width=2)
    draw.text((margin, 20), "Downhill road projection error: flat assumption vs synchronized plane", fill="black")
    for index, row in enumerate(rows):
        x = margin + index * (width - 2 * margin) / (len(rows) - 1)
        y_flat = height - margin - row["flat_error_m"] / maximum * (height - 2 * margin)
        y_comp = height - margin - row["compensated_error_m"] / maximum * (height - 2 * margin)
        draw.ellipse((x - 5, y_flat - 5, x + 5, y_flat + 5), fill=(220, 50, 50))
        draw.ellipse((x - 5, y_comp - 5, x + 5, y_comp + 5), fill=(40, 150, 70))
        draw.text((x - 12, height - margin + 10), f"{row['truth_vehicle_xy_m'][0]:.0f}m", fill="black")
    draw.text((width - 300, 35), "red: fixed flat plane", fill=(220, 50, 50))
    draw.text((width - 300, 55), "green: synchronized plane", fill=(40, 150, 70))
    image.save(chart_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
