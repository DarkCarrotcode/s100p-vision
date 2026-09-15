from __future__ import annotations

import json
import math
from pathlib import Path

from sanitation_vision.geometry import CameraModel, Pose2D
from sanitation_vision.pose_buffer import PoseBuffer, PoseUnavailableError


def main() -> None:
    output = Path("output/pose_sync_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    camera = CameraModel(
        width=640, height=480, fx=450.0, fy=450.0,
        cx=320.0, cy=240.0, camera_height_m=1.0,
        pitch_down_deg=25.0, max_ground_range_m=15.0,
    )
    poses = PoseBuffer()
    poses.add(0.0, Pose2D(0.0, 0.0, 0.0))
    poses.add(0.2, Pose2D(0.24, 0.0, 0.0))
    camera_time = 0.1
    aligned = poses.lookup(camera_time)
    contact_vehicle = camera.pixel_to_vehicle_ground(320.0, 440.0)
    if contact_vehicle is None:
        raise RuntimeError("demo pixel did not intersect the configured ground plane")
    synchronized_map = aligned.pose.vehicle_to_map(contact_vehicle)
    naive_latest_map = Pose2D(0.24, 0.0, 0.0).vehicle_to_map(contact_vehicle)
    latest_pose_error = math.dist(synchronized_map, naive_latest_map)

    too_far_extrapolation_rejected = False
    try:
        poses.lookup(0.26)
    except PoseUnavailableError:
        too_far_extrapolation_rejected = True

    wrap = PoseBuffer()
    wrap.add(1.0, Pose2D(0.0, 0.0, 179.0))
    wrap.add(1.1, Pose2D(0.0, 0.0, -179.0))
    wrap_mid = wrap.lookup(1.05)
    payload = {
        "schema": "sanitation-pose-sync-demo/1",
        "provenance": "deterministic synthetic motion/pose regression; not target-vehicle localization evidence",
        "scenario": {
            "vehicle_speed_mps": 1.2,
            "camera_timestamp_s": camera_time,
            "pose_samples_s": [0.0, 0.2],
            "aligned_pose": aligned.to_dict(),
            "contact_vehicle_xy_m": list(contact_vehicle),
            "synchronized_map_xy_m": list(synchronized_map),
            "naive_latest_pose_map_xy_m": list(naive_latest_map),
            "naive_latest_pose_error_m": latest_pose_error,
            "theoretical_full_200ms_stale_error_m": 1.2 * 0.2,
            "wrap_mid_yaw_deg": wrap_mid.pose.yaw_deg,
        },
        "checks": {
            "camera_time_interpolated": aligned.method == "interpolated",
            "interpolated_x_is_0_12m": math.isclose(aligned.pose.x_m, 0.12, abs_tol=1e-12),
            "naive_latest_pose_introduces_0_12m_error": math.isclose(latest_pose_error, 0.12, abs_tol=1e-12),
            "extrapolation_beyond_50ms_rejected": too_far_extrapolation_rejected,
            "yaw_wrap_uses_short_arc": math.isclose(abs(wrap_mid.pose.yaw_deg), 180.0, abs_tol=1e-12),
        },
    }
    payload["passed"] = all(payload["checks"].values())
    report = output / "report.json"
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["passed"] else 2)


if __name__ == "__main__":
    main()
