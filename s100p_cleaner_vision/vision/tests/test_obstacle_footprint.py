import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.ground_localizer import GroundCalibration
from cleaner_vision.obstacle_footprint import CalibratedObstacleFootprintProjector
from cleaner_vision.protocol import Detection, FrameDetections, ImageInfo, ModelInfo, Position, Timing
from cleaner_vision.tracker import CandidateDetection
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.pose_buffer import PoseBuffer


def _calibration(root: str) -> GroundCalibration:
    path = Path(root) / "calibration.json"
    path.write_text(json.dumps({
        "protocol": "cleaner.camera-ground-calibration/1.0",
        "source_name": "synthetic_footprint_test",
        "camera": {
            "width": 640, "height": 480, "fx": 500.0, "fy": 500.0,
            "cx": 320.0, "cy": 240.0, "camera_height_m": 1.0,
            "pitch_down_deg": 45.0, "max_ground_range_m": 10.0,
        },
        "ground_plane": {
            "normal_vehicle_xyz": [0, 0, 1], "offset_m": 0,
            "confidence": 0.98, "source": "synthetic_flat_test",
        },
        "validation": {
            "mean_error_m": 0.02, "p95_error_m": 0.04,
            "max_error_m": 0.08, "independent_points": 8,
        },
    }), encoding="utf-8")
    return GroundCalibration.from_file(path)


def _pair(polygon=True):
    raw = CandidateDetection(
        1, "static_obstacle", 0.9, (240.0, 260.0, 400.0, 420.0),
        ((240.0, 260.0), (400.0, 260.0), (390.0, 420.0), (250.0, 400.0))
        if polygon else (),
    )
    tracked = Detection(
        "track-000007", 1, "static_obstacle", 0.9,
        raw.bbox_xyxy_px,
        tuple((value / dimension) for value, dimension in zip(
            raw.bbox_xyxy_px, (640, 480, 640, 480)
        )),
        Position.invalid("not_needed_for_footprint"),
    )
    return tracked, raw


def _event(tracked):
    return FrameDetections(
        "camera-front", "optical", 3, 1_100_000_000, 1_110_000_000,
        ImageInfo(640, 480),
        ModelInfo("obstacle", "candidate", 640, 640, "test", "a" * 64),
        (tracked,), Timing(1, 2, 1, 0, 4),
    )


class ObstacleFootprintTests(unittest.TestCase):
    def _projector(self, directory):
        poses = PoseBuffer()
        poses.add(1.0, Pose2D(10.0, 2.0, 0.0))
        poses.add(1.2, Pose2D(10.2, 2.0, 0.0))
        return CalibratedObstacleFootprintProjector(_calibration(directory), poses)

    def test_polygon_lower_envelope_projects_multiple_map_contacts(self):
        with tempfile.TemporaryDirectory() as directory:
            projector = self._projector(directory)
            tracked, raw = _pair()
            frame, rejected = projector.project_frame(
                _event(tracked), [raw],
                static_classes={"static_obstacle"}, dynamic_classes=set(),
            )
        self.assertEqual(rejected, {})
        self.assertEqual(len(frame.footprints), 1)
        self.assertGreaterEqual(len(frame.footprints[0].points_map_xy_m), 3)
        self.assertIn("lower_envelope", frame.footprints[0].position_method)
        self.assertFalse(frame.to_dict()["free_space_inferred"])
        self.assertFalse(frame.to_dict()["motion_authorized"])

    def test_box_only_obstacle_is_rejected_in_strict_segmentation_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            projector = self._projector(directory)
            tracked, raw = _pair(False)
            frame, rejected = projector.project_frame(
                _event(tracked), [raw],
                static_classes={"static_obstacle"}, dynamic_classes=set(),
            )
        self.assertEqual(frame.footprints, ())
        self.assertEqual(rejected, {"segmentation_polygon_required": 1})

    def test_sidecar_rejects_wrong_event_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            projector = self._projector(directory)
            tracked, raw = _pair()
            frame, _ = projector.project_frame(
                _event(tracked), [raw],
                static_classes={"static_obstacle"}, dynamic_classes=set(),
            )
        changed = FrameDetections(**{**_event(tracked).__dict__, "frame_seq": 4})
        with self.assertRaisesRegex(ValueError, "exact detection event"):
            frame.validate(changed)


if __name__ == "__main__":
    unittest.main()
