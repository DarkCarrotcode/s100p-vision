from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw

from sanitation_vision.ground_plane_estimation import estimate_ground_plane


def main() -> None:
    output = Path("output/ground_plane_estimation_demo").resolve()
    paths = {
        "points": output / "synthetic_points_v1.npz",
        "report": output / "report_v1.json",
        "chart": output / "side_view_v1.png",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("ground-plane estimation demo outputs are immutable; choose a new version")
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(17)
    truth_tilt_deg = 8.0
    truth_offset_m = 0.04
    angle = math.radians(truth_tilt_deg)
    truth_normal = np.asarray([math.sin(angle), 0.0, math.cos(angle)])
    x = rng.uniform(0.5, 9.0, 1000)
    y = rng.uniform(-2.5, 2.5, 1000)
    z = -(truth_normal[0] * x + truth_normal[1] * y + truth_offset_m) / truth_normal[2]
    road = np.column_stack((x, y, z))
    road += rng.normal(0.0, 0.008, road.shape) * truth_normal
    obstacles = np.column_stack((
        rng.uniform(0.5, 9.0, 220),
        rng.uniform(-2.5, 2.5, 220),
        rng.uniform(-0.2, 1.5, 220),
    ))
    points = np.vstack((road, obstacles))
    np.savez_compressed(paths["points"], points_vehicle_xyz=points, timestamp_s=np.asarray([1.0]))

    estimate = estimate_ground_plane(points)
    if estimate.plane is None:
        raise RuntimeError("synthetic plane unexpectedly failed qualification")
    angle_error = math.degrees(math.acos(float(np.clip(
        np.dot(estimate.plane.normal, truth_normal), -1.0, 1.0
    ))))
    narrow = road[:70].copy()
    narrow[:, 1] = np.linspace(-0.1, 0.1, len(narrow))
    narrow_estimate = estimate_ground_plane(narrow)

    timings_ms = []
    for _ in range(30):
        started = time.perf_counter()
        estimate_ground_plane(points)
        timings_ms.append((time.perf_counter() - started) * 1000.0)
    report = {
        "schema": "sanitation-ground-plane-estimation-demo/1",
        "evidence_scope": "synthetic",
        "truth": {
            "normal_vehicle_xyz": truth_normal.tolist(),
            "offset_m": truth_offset_m,
            "tilt_deg": truth_tilt_deg,
            "road_points": len(road),
            "obstacle_outliers": len(obstacles),
        },
        "estimate": estimate.to_dict(),
        "errors": {
            "normal_angle_deg": angle_error,
            "offset_m": abs(estimate.plane.offset_m - truth_offset_m),
        },
        "narrow_support_rejection": narrow_estimate.to_dict(),
        "workstation_cpu_timing_ms": {
            "runs": len(timings_ms),
            "mean": float(np.mean(timings_ms)),
            "p95": float(np.percentile(timings_ms, 95)),
            "maximum": max(timings_ms),
        },
        "checks": {
            "outlier_cloud_qualified": estimate.qualified,
            "normal_error_below_0_1_deg": angle_error < 0.1,
            "offset_error_below_1_cm": abs(estimate.plane.offset_m - truth_offset_m) < 0.01,
            "narrow_support_rejected": not narrow_estimate.qualified,
        },
        "scope": (
            "Synthetic point-cloud and workstation CPU regression only. Timing is not S100P data, "
            "and geometric qualification is not target-vehicle road-plane accuracy evidence."
        ),
    }
    report["passed"] = all(report["checks"].values())
    paths["report"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    width, height, margin = 960, 560, 60
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    x_min, x_max, z_min, z_max = 0.0, 10.0, -1.8, 1.8

    def canvas(point_x: float, point_z: float) -> tuple[float, float]:
        return (
            margin + (point_x - x_min) / (x_max - x_min) * (width - 2 * margin),
            height - margin - (point_z - z_min) / (z_max - z_min) * (height - 2 * margin),
        )

    draw.line((*canvas(0, 0), *canvas(10, 0)), fill=(180, 180, 180), width=1)
    for point in obstacles[::2]:
        px, py = canvas(float(point[0]), float(point[2]))
        draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=(210, 70, 70))
    for point in road[::3]:
        px, py = canvas(float(point[0]), float(point[2]))
        draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=(50, 145, 80))
    fit = estimate.plane
    fit_z0 = -(fit.normal[0] * 0.3 + fit.offset_m) / fit.normal[2]
    fit_z1 = -(fit.normal[0] * 9.5 + fit.offset_m) / fit.normal[2]
    draw.line((*canvas(0.3, fit_z0), *canvas(9.5, fit_z1)), fill=(25, 70, 210), width=3)
    draw.text((margin, 18), "Vehicle x-z side view: road points, obstacle outliers, fitted plane", fill="black")
    draw.text((width - 280, 20), "green road / red outlier / blue fit", fill="black")
    image.save(paths["chart"])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
