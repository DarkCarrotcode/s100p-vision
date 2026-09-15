import math
import unittest

import numpy as np

from sanitation_vision.geometry import CameraModel, GroundPlane, Pose2D
from sanitation_vision.types import Detection


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraModel(1280, 720, 820.0, 820.0, 640.0, 360.0, 1.05, 22.0, 20.0)

    def test_lower_pixel_is_closer(self):
        far = self.camera.pixel_to_vehicle_ground(640, 380)
        near = self.camera.pixel_to_vehicle_ground(640, 650)
        self.assertIsNotNone(far)
        self.assertIsNotNone(near)
        self.assertGreater(far[0], near[0])

    def test_right_image_is_negative_vehicle_y(self):
        point = self.camera.pixel_to_vehicle_ground(900, 600)
        self.assertIsNotNone(point)
        self.assertLess(point[1], 0.0)

    def test_pose_transform(self):
        x, y = Pose2D(2.0, 3.0, 90.0).vehicle_to_map((1.0, 0.0))
        self.assertAlmostEqual(x, 2.0, places=6)
        self.assertAlmostEqual(y, 4.0, places=6)

    def test_polygon_contact_band_has_width(self):
        detection = Detection(
            "leaf", 0.9, (295, 545, 480, 638),
            ((300, 586), (350, 548), (430, 555), (475, 606), (420, 635), (330, 630)),
        )
        left, center, right = detection.contact_pixels()
        self.assertLess(left[0], center[0])
        self.assertLess(center[0], right[0])

    def test_polygon_contact_band_samples_ordered_lower_envelope(self):
        detection = Detection(
            "car", 0.9, (100.0, 100.0, 260.0, 260.0),
            (
                (100.0, 100.0), (260.0, 100.0),
                (260.0, 210.0), (220.0, 240.0),
                (180.0, 225.0), (140.0, 260.0), (100.0, 210.0),
            ),
        )
        band = detection.contact_band_pixels(maximum_points=17)
        self.assertGreater(len(band), 3)
        self.assertLessEqual(len(band), 17)
        self.assertEqual([point[0] for point in band], sorted(point[0] for point in band))
        self.assertAlmostEqual(band[0][0], 100.0)
        self.assertAlmostEqual(band[-1][0], 260.0)
        self.assertGreater(max(point[1] for point in band), min(point[1] for point in band) + 30.0)

    def test_bbox_contact_band_stays_three_point_compatible(self):
        detection = Detection("cone", 0.9, (10.0, 20.0, 40.0, 80.0))
        self.assertEqual(detection.contact_band_pixels(), detection.contact_pixels())

    def test_polygon_contact_band_rejects_too_small_sampling_budget(self):
        detection = Detection(
            "car", 0.9, (0.0, 0.0, 10.0, 10.0),
            ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)),
        )
        with self.assertRaisesRegex(ValueError, "at least three"):
            detection.contact_band_pixels(maximum_points=2)

    def test_ground_pixel_round_trip(self):
        pixel = self.camera.vehicle_ground_to_pixel(3.0, -0.5)
        self.assertIsNotNone(pixel)
        restored = self.camera.pixel_to_vehicle_ground(*pixel)
        self.assertIsNotNone(restored)
        self.assertAlmostEqual(restored[0], 3.0, places=6)
        self.assertAlmostEqual(restored[1], -0.5, places=6)

    def test_full_extrinsics_support_camera_offset_and_yaw(self):
        base_rotation, _ = self.camera.extrinsics()
        yaw = np.deg2rad(10.0)
        yaw_rotation = np.asarray([
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ])
        rotation = yaw_rotation @ base_rotation
        camera = CameraModel(
            1280, 720, 820.0, 820.0, 640.0, 360.0, 1.05, 22.0, 20.0,
            tuple(tuple(float(value) for value in row) for row in rotation),
            (0.35, 0.12, 1.05),
        )
        camera.validate()
        pixel = camera.vehicle_ground_to_pixel(4.0, 0.4)
        restored = camera.pixel_to_vehicle_ground(*pixel)
        self.assertAlmostEqual(restored[0], 4.0, places=6)
        self.assertAlmostEqual(restored[1], 0.4, places=6)

    def test_from_dict_keeps_legacy_configs_backward_compatible(self):
        camera = CameraModel.from_dict({
            "width": 640, "height": 480, "fx": 450.0, "fy": 450.0,
            "cx": 320.0, "cy": 240.0, "camera_height_m": 1.0,
            "pitch_down_deg": 25.0,
        })
        self.assertIsNone(camera.rotation_camera_to_vehicle)
        self.assertEqual(camera.excluded_image_polygons, ())
        camera.validate()

    def test_excluded_image_polygon_round_trip_and_boundary_filter(self):
        payload = self.camera.to_dict()
        payload["excluded_image_polygons"] = [
            [[0.0, 600.0], [1280.0, 600.0], [1280.0, 720.0], [0.0, 720.0]],
        ]
        camera = CameraModel.from_dict(payload)
        camera.validate()
        self.assertTrue(camera.is_pixel_excluded(640.0, 650.0))
        self.assertTrue(camera.is_pixel_excluded(0.0, 600.0))
        self.assertFalse(camera.is_pixel_excluded(640.0, 599.0))
        self.assertEqual(
            camera.filter_excluded_pixels([(10.0, 500.0), (10.0, 650.0)]),
            [(10.0, 500.0)],
        )
        self.assertEqual(CameraModel.from_dict(camera.to_dict()), camera)

    def test_invalid_excluded_image_polygons_are_rejected(self):
        base = self.camera.to_dict()
        for polygon, message in (
            ([[0, 0], [1, 1]], "at least three"),
            ([[0, 0], [10, 0], [20, 0]], "degenerate"),
            ([[0, 0], [10, 10], [0, 10], [10, 0]], "self-intersecting"),
            ([[-1, 0], [10, 0], [10, 10]], "outside image width"),
        ):
            payload = {**base, "excluded_image_polygons": [polygon]}
            with self.assertRaisesRegex(ValueError, message):
                CameraModel.from_dict(payload).validate()

    def test_invalid_full_rotation_is_rejected(self):
        camera = CameraModel(
            640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0,
            ((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 1.0),
        )
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            camera.validate()

    def test_tilted_ground_plane_round_trip_and_flat_projection_bias(self):
        angle = np.deg2rad(8.0)
        plane = GroundPlane(
            (-float(np.sin(angle)), 0.0, float(np.cos(angle))),
            source="lidar_plane",
        )
        pixel = self.camera.vehicle_ground_to_pixel(4.0, 0.5, plane)
        self.assertIsNotNone(pixel)
        restored = self.camera.pixel_to_vehicle_ground(*pixel, plane)
        self.assertAlmostEqual(restored[0], 4.0, places=6)
        self.assertAlmostEqual(restored[1], 0.5, places=6)
        flat = self.camera.pixel_to_vehicle_ground(*pixel)
        self.assertGreater(abs(flat[0] - 4.0), 0.5)

    def test_raw_imu_cannot_be_declared_as_ground_plane(self):
        with self.assertRaisesRegex(ValueError, "raw IMU"):
            GroundPlane(source="raw_imu").validate()

    def test_vectorized_tilted_projection_matches_scalar_projection(self):
        plane = GroundPlane(
            normal_vehicle_xyz=(math.sin(math.radians(7.0)), 0.0, math.cos(math.radians(7.0))),
            confidence=0.95,
            source="lidar_plane",
        )
        pixels = [(500.0, 500.0), (640.0, 430.0), (760.0, 510.0)]
        expected = [self.camera.pixel_to_vehicle_ground(*pixel, plane) for pixel in pixels]
        self.assertEqual(self.camera.pixels_to_vehicle_ground(pixels, plane), expected)

    def test_ground_horizon_follows_tilted_plane(self):
        plane = GroundPlane(
            normal_vehicle_xyz=(math.sin(math.radians(8.0)), 0.0, math.cos(math.radians(8.0))),
            confidence=0.95,
            source="stereo_plane",
        )
        horizon_y = self.camera.ground_horizon_y(plane)
        rotation, _ = self.camera.extrinsics()
        ray_camera = np.asarray(
            [0.0, (horizon_y - self.camera.cy) / self.camera.fy, 1.0], dtype=np.float64
        )
        self.assertAlmostEqual(float(np.dot(plane.normal, rotation @ ray_camera)), 0.0, places=10)
        self.assertNotAlmostEqual(horizon_y, self.camera.ground_horizon_y(), places=3)


if __name__ == "__main__":
    unittest.main()
