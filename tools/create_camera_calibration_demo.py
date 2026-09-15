from __future__ import annotations

import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from sanitation_vision.geometry import CameraModel


def main() -> None:
    output = Path("output/camera_calibration_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    intrinsics = CameraModel(1280, 720, 820.0, 815.0, 640.0, 360.0, 1.0, 20.0, 20.0)
    legacy = CameraModel(1280, 720, 820.0, 815.0, 640.0, 360.0, 1.10, 24.0, 20.0)
    base_rotation, _ = legacy.extrinsics()
    yaw = math.radians(4.0)
    yaw_rotation = np.asarray([
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation = yaw_rotation @ base_rotation
    truth = CameraModel(
        1280, 720, 820.0, 815.0, 640.0, 360.0, 1.10, 24.0, 20.0,
        tuple(tuple(float(value) for value in row) for row in rotation),
        (0.25, 0.08, 1.10),
    )
    generator = np.random.default_rng(42)

    def rows(coordinates: list[tuple[float, float]], prefix: str) -> list[dict]:
        result = []
        for index, ground in enumerate(coordinates):
            pixel = truth.vehicle_ground_to_pixel(*ground)
            if pixel is None:
                raise RuntimeError("synthetic control point is not visible")
            noisy_pixel = (
                float(pixel[0] + generator.normal(0.0, 0.50)),
                float(pixel[1] + generator.normal(0.0, 0.50)),
            )
            result.append({
                "point_id": f"{prefix}-{index:02d}",
                "pixel_uv": list(noisy_pixel),
                "vehicle_xy_m": list(ground),
            })
        return result

    payload = {
        "schema": "sanitation-camera-ground-control-points/1",
        "evidence_scope": "synthetic",
        "provenance": "synthetic controls with deterministic 0.50 px Gaussian click noise; not target-vehicle calibration evidence",
        "pixel_noise_sigma_px": 0.50,
        "camera_intrinsics": intrinsics.to_dict(),
        "calibration_points": rows([
            (2.0, -0.8), (2.0, 0.8), (3.5, -1.2), (3.5, 1.2),
            (5.0, -1.5), (5.0, 0.0), (5.0, 1.5), (7.0, -1.0),
            (7.0, 1.0), (9.0, 0.0),
        ], "cal"),
        "validation_points": rows([
            (2.5, -0.3), (2.8, 0.5), (4.2, -0.6), (6.0, 0.7), (8.0, -0.4),
        ], "val"),
        "synthetic_truth": truth.to_dict(),
    }
    path = output / "control_points.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
