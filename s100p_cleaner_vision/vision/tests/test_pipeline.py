from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from cleaner_vision.pipeline import VisionPipeline
from cleaner_vision.protocol import ModelInfo
from cleaner_vision.tracker import CandidateDetection
from cleaner_vision.ground_localizer import GroundCalibration
from cleaner_vision.obstacle_footprint import CalibratedObstacleFootprintProjector
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.pose_buffer import PoseBuffer


class FakeBackend:
    model_info = ModelInfo("fake-yolo", "test", 64, 64, "unit-test")

    def predict(self, image):
        del image
        return [CandidateDetection(0, "litter", 0.8, (5.0, 5.0, 15.0, 15.0))], {
            "preprocess": 0.1,
            "inference": 0.2,
            "postprocess": 0.1,
        }


class ObstacleBackend:
    model_info = ModelInfo("obstacle", "test", 640, 640, "unit-test", "a" * 64)

    def __init__(self):
        self.calls = 0

    def predict(self, image):
        del image
        self.calls += 1
        return [CandidateDetection(
            0, "static_obstacle", 0.9, (240.0, 260.0, 400.0, 420.0),
            ((240.0, 260.0), (400.0, 260.0), (390.0, 420.0), (250.0, 400.0)),
        )], {"preprocess": 0.1, "inference": 0.2, "postprocess": 0.1}


class PipelineTests(unittest.TestCase):
    def test_default_localizer_fails_closed(self) -> None:
        pipeline = VisionPipeline(FakeBackend(), allowed_classes={0: "litter"})
        event = pipeline.process(
            object(), image_width=20, image_height=20, frame_seq=1, capture_monotonic_ns=1
        )
        self.assertFalse(event.detections[0].position.valid)
        self.assertEqual(
            event.detections[0].position.method,
            "camera_calibration_or_depth_unavailable",
        )

    def test_frame_sequence_must_increase(self) -> None:
        pipeline = VisionPipeline(FakeBackend())
        pipeline.process(object(), image_width=20, image_height=20, frame_seq=1, capture_monotonic_ns=1)
        with self.assertRaisesRegex(ValueError, "frame_seq"):
            pipeline.process(object(), image_width=20, image_height=20, frame_seq=1, capture_monotonic_ns=2)

    def test_footprint_path_uses_same_single_inference_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps({
                "protocol": "cleaner.camera-ground-calibration/1.0",
                "source_name": "synthetic_pipeline_test",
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
            calibration = GroundCalibration.from_file(path)
        poses = PoseBuffer()
        poses.add(1.0, Pose2D())
        poses.add(1.2, Pose2D(0.1, 0.0, 0.0))
        backend = ObstacleBackend()
        pipeline = VisionPipeline(
            backend, allowed_classes={0: "static_obstacle"}
        )
        event, footprints, rejected = pipeline.process_with_obstacle_footprints(
            object(), image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=1_100_000_000,
            projector=CalibratedObstacleFootprintProjector(calibration, poses),
            static_classes={"static_obstacle"}, dynamic_classes=set(),
        )
        self.assertEqual(backend.calls, 1)
        self.assertEqual(footprints.frame_seq, event.frame_seq)
        self.assertEqual(len(footprints.footprints), 1)
        self.assertEqual(rejected, {})


if __name__ == "__main__":
    unittest.main()
