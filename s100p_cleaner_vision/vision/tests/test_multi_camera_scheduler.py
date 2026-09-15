import unittest

from cleaner_vision.multi_camera_scheduler import (
    CAMERA_ROLES,
    CameraFrame,
    MultiCameraComputeScheduler,
    MultiCameraSchedulerConfig,
)


def submit_four(
    scheduler: MultiCameraComputeScheduler,
    *,
    sequence: int = 1,
    capture_ns: int = 1_000_000_000,
) -> None:
    for camera in CAMERA_ROLES:
        scheduler.submit(CameraFrame(camera, sequence, capture_ns, f"{camera}-{sequence}"))


class MultiCameraComputeSchedulerTests(unittest.TestCase):
    def test_latest_slot_replaces_per_camera_and_obstacles_win_first_cycle(self) -> None:
        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        scheduler.submit(CameraFrame("front", 2, 1_001_000_000, "front-new"))
        decision = scheduler.schedule(1_002_000_000)
        self.assertEqual(
            {(job.camera_role, job.model_role) for job in decision.jobs},
            {
                ("front_left", "obstacle"),
                ("front", "obstacle"),
                ("front_right", "obstacle"),
                ("rear", "obstacle"),
            },
        )
        front = next(job for job in decision.jobs if job.camera_role == "front")
        self.assertEqual(front.frame.payload, "front-new")
        self.assertFalse(decision.motion_authorized)
        self.assertEqual(scheduler.report()["statistics"]["replaced_pending"]["front"], 1)

    def test_same_frames_can_feed_search_once_after_obstacle(self) -> None:
        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        first = scheduler.schedule(1_001_000_000)
        second = scheduler.schedule(1_002_000_000)
        third = scheduler.schedule(1_003_000_000)
        self.assertTrue(all(job.model_role == "obstacle" for job in first.jobs))
        self.assertEqual(
            {(job.camera_role, job.model_role) for job in second.jobs},
            {(camera, "search") for camera in CAMERA_ROLES},
        )
        self.assertEqual(third.jobs, ())
        self.assertEqual(scheduler.report()["latest_frame_slots"], [])

    def test_high_speed_keeps_front_search_and_suppresses_side_search(self) -> None:
        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        scheduler.schedule(
            1_001_000_000,
            vehicle_speed_mps=1.2,
            speed_sample_monotonic_ns=1_000_000_000,
        )
        decision = scheduler.schedule(
            1_002_000_000,
            vehicle_speed_mps=1.2,
            speed_sample_monotonic_ns=1_000_000_000,
        )
        self.assertEqual(
            [(job.camera_role, job.model_role) for job in decision.jobs],
            [("front", "search")],
        )
        self.assertTrue(decision.side_search_suppressed)
        self.assertAlmostEqual(decision.required_obstacle_fps, 12.0)
        self.assertAlmostEqual(decision.maximum_front_supported_speed_mps, 0.8)
        self.assertFalse(decision.obstacle_spatial_sampling_met)
        self.assertFalse(decision.motion_authorized)

    def test_front_spatial_sampling_gate_requires_fresh_speed_within_rate(self) -> None:
        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        unknown = scheduler.schedule(1_001_000_000)
        self.assertIsNone(unknown.obstacle_spatial_sampling_met)

        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        supported = scheduler.schedule(
            1_001_000_000,
            vehicle_speed_mps=0.8,
            speed_sample_monotonic_ns=1_000_000_000,
        )
        self.assertTrue(supported.obstacle_spatial_sampling_met)

        scheduler = MultiCameraComputeScheduler()
        submit_four(scheduler)
        stale = scheduler.schedule(
            1_200_000_000,
            vehicle_speed_mps=0.2,
            speed_sample_monotonic_ns=1_000_000_000,
        )
        self.assertFalse(stale.obstacle_spatial_sampling_met)

    def test_turning_side_obstacle_is_second_when_budget_is_two(self) -> None:
        scheduler = MultiCameraComputeScheduler(
            MultiCameraSchedulerConfig(maximum_jobs_per_cycle=2)
        )
        submit_four(scheduler)
        left_turn = scheduler.schedule(1_001_000_000, yaw_rate_rps=0.2)
        self.assertEqual(
            [(job.camera_role, job.model_role) for job in left_turn.jobs],
            [("front", "obstacle"), ("front_left", "obstacle")],
        )
        remaining = scheduler.schedule(1_002_000_000, yaw_rate_rps=0.2)
        self.assertEqual(remaining.jobs[0].camera_role, "front_right")
        self.assertEqual(remaining.jobs[0].model_role, "obstacle")

    def test_stale_frames_are_dropped_for_all_cameras(self) -> None:
        scheduler = MultiCameraComputeScheduler(
            MultiCameraSchedulerConfig(maximum_input_age_ms=20.0)
        )
        submit_four(scheduler)
        decision = scheduler.schedule(1_021_000_000)
        self.assertEqual(decision.jobs, ())
        self.assertEqual(decision.stale_camera_roles, CAMERA_ROLES)
        self.assertEqual(
            scheduler.report()["statistics"]["stale_dropped"],
            {camera: 1 for camera in CAMERA_ROLES},
        )

    def test_critical_mode_removes_side_search_but_not_obstacles(self) -> None:
        scheduler = MultiCameraComputeScheduler(MultiCameraSchedulerConfig(
            degrade_after_misses=1,
            critical_after_misses=2,
        ))
        self.assertEqual(scheduler.observe_cycle(101.0), "degraded")
        self.assertEqual(scheduler.observe_cycle(101.0), "critical")
        submit_four(scheduler)
        first = scheduler.schedule(1_001_000_000)
        second = scheduler.schedule(1_002_000_000)
        self.assertEqual(len(first.jobs), 4)
        self.assertTrue(all(job.model_role == "obstacle" for job in first.jobs))
        self.assertEqual(
            [(job.camera_role, job.model_role) for job in second.jobs],
            [("front", "search")],
        )

    def test_reverse_motion_prioritizes_rear_obstacle(self) -> None:
        scheduler = MultiCameraComputeScheduler(
            MultiCameraSchedulerConfig(maximum_jobs_per_cycle=2)
        )
        submit_four(scheduler)
        decision = scheduler.schedule(
            1_001_000_000,
            vehicle_speed_mps=-0.4,
            speed_sample_monotonic_ns=1_000_000_000,
        )
        self.assertEqual(decision.jobs[0].camera_role, "rear")
        self.assertEqual(decision.jobs[0].model_role, "obstacle")

    def test_per_camera_clocks_and_speed_evidence_fail_closed(self) -> None:
        scheduler = MultiCameraComputeScheduler()
        scheduler.submit(CameraFrame("front", 1, 1_000_000_000, None))
        scheduler.submit(CameraFrame("front_left", 1, 1_000_000_000, None))
        with self.assertRaisesRegex(ValueError, "strictly increase per camera"):
            scheduler.submit(CameraFrame("front", 1, 1_001_000_000, None))
        with self.assertRaisesRegex(ValueError, "supplied together"):
            scheduler.schedule(1_001_000_000, vehicle_speed_mps=0.2)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            scheduler.schedule(
                1_001_000_000,
                vehicle_speed_mps=6.0,
                speed_sample_monotonic_ns=1_000_000_000,
            )


if __name__ == "__main__":
    unittest.main()
