import json
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from sanitation_vision.geometry import CameraModel
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import PlannerConfig
from sanitation_vision.sequence import SequenceProcessor
from sanitation_vision.tiled_mapping import TiledSemanticMap
from sanitation_vision.types import Detection


class SequenceTests(unittest.TestCase):
    def test_tiled_sequence_rolls_before_leaving_local_map_and_commits_each_window(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        config = GridConfig(
            width_m=10.0,
            height_m=10.0,
            resolution_m=0.5,
            origin_x_m=0.0,
            origin_y_m=0.0,
        )
        atlas = TiledSemanticMap(tile_size_m=10.0, grid_template=config)
        frames = [
            {
                "timestamp_s": float(index * 10),
                "pose": {"x_m": x_m, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [],
            }
            for index, x_m in enumerate((0.0, 20.0))
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "rolling.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(
                camera,
                grid_config=config,
                tiled_map=atlas,
                tiled_source_prefix="rolling-test",
                tiled_roll_margin_m=2.0,
            )
            records, route = processor.process_manifest(
                str(manifest), str(root / "out"), create_plan=False
            )
            restored_window = SemanticOccupancyGrid.load(str(root / "out" / "grid.npz"))
        self.assertIsNone(route)
        self.assertEqual(len(processor.tiled_commits), 2)
        self.assertEqual(atlas.revision, 2)
        self.assertGreater(atlas.coverage_summary()["observed_cells"], 0)
        self.assertEqual(records[1]["tiled_map"]["committed_windows"], 1)
        self.assertEqual(restored_window.lineage_id, atlas.lineage_id)
        self.assertLessEqual(restored_window.config.origin_x_m, 20.0)
        self.assertGreater(restored_window.config.origin_x_m + restored_window.config.width_m, 20.0)

    def test_detector_infers_images_and_snapshots_auditable_results(self):
        class FakeDetector:
            def __init__(self):
                self.calls = 0

            def predict(self, image_path: str) -> list[Detection]:
                self.calls += 1
                return [Detection("leaf", 0.95, (260.0, 330.0, 360.0, 440.0))]

        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (640, 480), "gray").save(root / "frame.png")
            manifest = root / "recorded.json"
            manifest.write_text(json.dumps([
                {
                    "timestamp_s": timestamp,
                    "image": "frame.png",
                    "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                }
                for timestamp in (0.0, 0.5)
            ]), encoding="utf-8")
            detector = FakeDetector()
            records, route = SequenceProcessor(
                camera,
                detector=detector,
                planner_config=PlannerConfig(
                    vehicle_radius_m=0.1,
                    safety_margin_m=0.1,
                    minimum_litter_observations=2,
                ),
            ).process_manifest(str(manifest), str(root / "out"))
            self.assertEqual(detector.calls, 2)
            self.assertEqual(records[0]["detections"]["kind"], "model")
            self.assertIsNotNone(records[0]["detections"]["runtime_ms"])
            self.assertEqual(len(records[0]["detections"]["image_sha256"]), 64)
            self.assertTrue(Path(records[0]["detections"]["snapshot"]).is_file())
            self.assertIsNotNone(route)
            self.assertGreaterEqual(len(route.legs), 1)

    def test_planning_rejects_a_stale_pose_when_latest_frame_is_unsynchronized(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        manifest_payload = {
            "pose_samples": [
                {"timestamp_s": 0.0, "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                {"timestamp_s": 0.1, "x_m": 0.1, "y_m": 0.0, "yaw_deg": 0.0},
            ],
            "frames": [
                {"timestamp_s": 0.05, "detections": []},
                {"timestamp_s": 0.30, "detections": []},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "latest_pose_missing.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "latest camera frame"):
                SequenceProcessor(camera).process_manifest(str(manifest), str(root / "out"))

    def test_recorded_image_must_match_calibrated_camera_resolution(self):
        class EmptyDetector:
            def predict(self, image_path: str) -> list[Detection]:
                return []

        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (320, 240), "gray").save(root / "wrong.png")
            manifest = root / "wrong_size.json"
            manifest.write_text(json.dumps([{
                "timestamp_s": 0.0,
                "image": "wrong.png",
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
            }]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match calibrated camera"):
                SequenceProcessor(camera, detector=EmptyDetector()).process_manifest(
                    str(manifest), str(root / "out"), create_plan=False
                )

    def test_one_frame_static_obstacle_expires_from_timestamped_sequence(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = [
            {
                "timestamp_s": 0.0,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "cone", "score": 0.95, "bbox_xyxy": [390, 300, 450, 440]},
                ],
            },
            *[
                {
                    "timestamp_s": timestamp,
                    "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                    "detections": [],
                }
                for timestamp in (2.0, 2.1, 2.2)
            ],
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "static_one_frame.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(camera)
            processor.process_manifest(str(manifest), str(root / "out"), create_plan=False)
            self.assertEqual(int(processor.grid.static_hits.max()), 0)
            self.assertFalse((processor.grid.probabilities(False) > 0.62).any())

    def test_two_frame_static_obstacle_remains_confirmed(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = []
        for timestamp in (0.0, 0.5):
            frames.append({
                "timestamp_s": timestamp,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "cone", "score": 0.95, "bbox_xyxy": [390, 300, 450, 440]},
                ],
            })
        frames.append({
            "timestamp_s": 2.0,
            "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
            "detections": [],
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "static_confirmed.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(camera)
            processor.process_manifest(str(manifest), str(root / "out"), create_plan=False)
            self.assertGreaterEqual(int(processor.grid.static_hits.max()), 2)
            self.assertTrue((processor.grid.probabilities(False) > 0.62).any())

    def test_unconfirmed_static_outside_new_camera_view_is_retained(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = [
            {
                "timestamp_s": 0.0,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "cone", "score": 0.95, "bbox_xyxy": [390, 300, 450, 440]},
                ],
            },
            {
                "timestamp_s": 2.0,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 180.0},
                "detections": [],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "static_out_of_view.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(camera)
            processor.process_manifest(str(manifest), str(root / "out"), create_plan=False)
            self.assertEqual(int(processor.grid.static_hits.max()), 1)
            self.assertTrue((processor.grid.probabilities(False) > 0.62).any())

    def test_sequence_rejects_planning_unconfirmed_litter(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        with self.assertRaisesRegex(ValueError, "cannot be lower"):
            SequenceProcessor(
                camera,
                grid_config=GridConfig(litter_confirmation_hits=2),
                planner_config=PlannerConfig(minimum_litter_observations=1),
            )

    def test_litter_hits_outside_confirmation_window_do_not_create_route(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = [
            {
                "timestamp_s": timestamp,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "leaf", "score": 0.95, "bbox_xyxy": [260, 330, 360, 440]},
                ],
            }
            for timestamp in (0.0, 2.0)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "late_hits.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(
                camera,
                grid_config=GridConfig(
                    litter_confirmation_hits=2,
                    litter_confirmation_window_s=1.0,
                ),
                planner_config=PlannerConfig(minimum_litter_observations=2),
            )
            _, route = processor.process_manifest(str(manifest), str(root / "out"))
            self.assertIsNotNone(route)
            self.assertEqual(route.legs, [])
            self.assertEqual(int(processor.grid.litter_hits.max()), 1)

    def test_confirmed_litter_survives_later_empty_frame(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = []
        for timestamp in (0.0, 0.5):
            frames.append({
                "timestamp_s": timestamp,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "leaf", "score": 0.95, "bbox_xyxy": [260, 330, 360, 440]},
                ],
            })
        frames.append({
            "timestamp_s": 5.0,
            "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
            "detections": [],
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "confirmed.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(
                camera,
                planner_config=PlannerConfig(minimum_litter_observations=2),
            )
            _, route = processor.process_manifest(str(manifest), str(root / "out"))
            self.assertIsNotNone(route)
            self.assertGreaterEqual(len(route.legs), 1)
            self.assertGreaterEqual(int(processor.grid.litter_hits.max()), 2)

    def test_temporal_fusion_and_plan(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = [
            {
                "timestamp_s": 0.0,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "leaf", "score": 0.95, "bbox_xyxy": [260, 330, 360, 440]},
                    {"label": "person", "score": 0.98, "bbox_xyxy": [390, 260, 470, 430], "dynamic": True},
                ],
            },
            {
                "timestamp_s": 0.1,
                "pose": {"x_m": 0.2, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [
                    {"label": "leaf", "score": 0.96, "bbox_xyxy": [235, 330, 335, 440]},
                    {"label": "cone", "score": 0.92, "bbox_xyxy": [480, 330, 535, 435]},
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "sequence.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            processor = SequenceProcessor(
                camera,
                grid_config=GridConfig(width_m=12, height_m=10, resolution_m=0.1, origin_x_m=-2, origin_y_m=-5),
                planner_config=PlannerConfig(
                    vehicle_radius_m=0.1,
                    safety_margin_m=0.1,
                    minimum_litter_observations=2,
                ),
            )
            records, route = processor.process_manifest(str(manifest), str(root / "out"))
            self.assertEqual(len(records), 2)
            self.assertIsNotNone(route)
            self.assertGreaterEqual(len(route.legs), 1)
            self.assertTrue((root / "out" / "grid.npz").exists())
            self.assertTrue((root / "out" / "plan.json").exists())

    def test_external_odometry_is_interpolated_at_camera_timestamp(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        manifest_payload = {
            "pose_samples": [
                {"timestamp_s": 1.0, "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                {"timestamp_s": 1.1, "x_m": 0.2, "y_m": 0.0, "yaw_deg": 10.0},
            ],
            "frames": [
                {
                    "timestamp_s": 1.05,
                    "detections": [
                        {"label": "leaf", "score": 0.95, "bbox_xyxy": [260, 330, 360, 440]},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "synchronized.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            records, route = SequenceProcessor(camera).process_manifest(
                str(manifest), str(root / "out"), create_plan=False
            )
            self.assertIsNone(route)
            self.assertTrue(records[0]["pose_sync"]["valid"])
            self.assertEqual(records[0]["pose_sync"]["method"], "interpolated")
            self.assertAlmostEqual(records[0]["pose"]["x_m"], 0.1)
            self.assertAlmostEqual(records[0]["pose"]["yaw_deg"], 5.0)
            self.assertGreaterEqual(len(records[0]["accepted"]), 1)

    def test_frame_with_untrustworthy_pose_gap_does_not_update_map(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        manifest_payload = {
            "pose_samples": [
                {"timestamp_s": 0.0, "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                {"timestamp_s": 0.3, "x_m": 0.3, "y_m": 0.0, "yaw_deg": 0.0},
            ],
            "frames": [
                {
                    "timestamp_s": 0.1,
                    "detections": [
                        {"label": "person", "score": 0.99, "bbox_xyxy": [300, 300, 360, 440], "dynamic": True},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "gap.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            processor = SequenceProcessor(camera)
            records, _ = processor.process_manifest(
                str(manifest), str(root / "out"), create_plan=False
            )
            self.assertFalse(records[0]["pose_sync"]["valid"])
            self.assertIn("bracket gap", records[0]["pose_sync"]["error"])
            self.assertEqual(records[0]["accepted"], [])
            self.assertEqual(processor.grid.observations, [])

    def test_manifest_cannot_silently_assume_origin_pose(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        frames = [{"timestamp_s": 0.0, "detections": []}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "missing_pose.json"
            manifest.write_text(json.dumps(frames), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inline pose"):
                SequenceProcessor(camera).process_manifest(
                    str(manifest), str(root / "out"), create_plan=False
                )

    def test_external_ground_plane_is_interpolated_at_camera_timestamp(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        angle = math.radians(4.0)
        manifest_payload = {
            "pose_samples": [
                {"timestamp_s": 1.0, "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                {"timestamp_s": 1.1, "x_m": 0.1, "y_m": 0.0, "yaw_deg": 0.0},
            ],
            "ground_plane_samples": [
                {"timestamp_s": 1.0, "normal_vehicle_xyz": [0.0, 0.0, 1.0], "confidence": 0.95, "source": "lidar_plane"},
                {"timestamp_s": 1.1, "normal_vehicle_xyz": [-math.sin(angle), 0.0, math.cos(angle)], "confidence": 0.95, "source": "lidar_plane"},
            ],
            "frames": [{
                "timestamp_s": 1.05,
                "detections": [{"label": "leaf", "score": 0.95, "bbox_xyxy": [260, 330, 360, 440]}],
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "plane.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            records, _ = SequenceProcessor(camera, require_ground_plane=True).process_manifest(
                str(manifest), str(root / "out"), create_plan=False
            )
            sync = records[0]["ground_plane_sync"]
            self.assertTrue(sync["valid"])
            self.assertEqual(sync["method"], "interpolated")
            self.assertAlmostEqual(sync["plane"]["normal_vehicle_xyz"][0], -0.034899, places=5)
            self.assertGreaterEqual(len(records[0]["accepted"]), 1)

    def test_required_missing_ground_plane_rejects_map_update(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        manifest_payload = [{
            "timestamp_s": 0.0,
            "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
            "detections": [{"label": "person", "score": 0.99, "bbox_xyxy": [300, 300, 360, 440], "dynamic": True}],
        }]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "missing_plane.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            processor = SequenceProcessor(camera, require_ground_plane=True)
            records, _ = processor.process_manifest(str(manifest), str(root / "out"), create_plan=False)
            self.assertFalse(records[0]["ground_plane_sync"]["valid"])
            self.assertEqual(records[0]["accepted"], [])
            self.assertEqual(processor.grid.observations, [])

    def test_dynamic_prediction_is_emitted_after_two_map_aligned_observations(self):
        camera = CameraModel(640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0)
        manifest_payload = [
            {
                "timestamp_s": 0.0,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [{
                    "label": "person", "score": 0.95,
                    "bbox_xyxy": [420, 300, 470, 450], "dynamic": True, "track_id": 4,
                }],
            },
            {
                "timestamp_s": 0.5,
                "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                "detections": [{
                    "label": "person", "score": 0.95,
                    "bbox_xyxy": [390, 300, 440, 450], "dynamic": True, "track_id": 4,
                }],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "dynamic.json"
            manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
            processor = SequenceProcessor(camera, predict_dynamic_obstacles=True)
            records, _ = processor.process_manifest(str(manifest), str(root / "out"), create_plan=False)
            self.assertEqual(records[0]["dynamic_tracking"]["predictions"], [])
            self.assertEqual(len(records[1]["dynamic_tracking"]["predictions"]), 1)
            self.assertTrue(any(
                observation["kind"] == "dynamic_prediction"
                for observation in processor.grid.observations
            ))


if __name__ == "__main__":
    unittest.main()
