import json
import hashlib
import os
import unittest
from pathlib import Path

from cleaner_vision.compute_scheduler import (
    AdaptiveComputeScheduler,
    ComputeSchedulerConfig,
    ScheduledFrame,
)


class ComputeSchedulerTests(unittest.TestCase):
    def test_queue_one_replaces_old_frame_and_never_authorizes_motion(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(1, 1_000_000_000, "old"))
        scheduler.submit(ScheduledFrame(2, 1_010_000_000, "new"))
        decision = scheduler.schedule(1_020_000_000, candidate_present=False)
        self.assertEqual(decision.frame.payload, "new")
        self.assertEqual(decision.roles, ("obstacle", "search"))
        self.assertFalse(decision.motion_authorized)
        self.assertEqual(scheduler.report()["statistics"]["replaced_pending"], 1)

    def test_candidate_work_is_triggered_and_not_starved(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(1, 1_000_000_000, None))
        self.assertEqual(
            scheduler.schedule(1_010_000_000, candidate_present=True).roles,
            ("obstacle", "search", "refine"),
        )
        scheduler.submit(ScheduledFrame(2, 1_100_000_000, None))
        self.assertEqual(
            scheduler.schedule(1_110_000_000, candidate_present=True).roles,
            ("obstacle", "search", "surface"),
        )
        scheduler.submit(ScheduledFrame(3, 1_200_000_000, None))
        self.assertEqual(
            scheduler.schedule(1_310_000_000, candidate_present=True).roles,
            ("obstacle", "search", "refine"),
        )

    def test_optional_role_is_never_dispatched_without_same_frame_search(self) -> None:
        scheduler = AdaptiveComputeScheduler(
            ComputeSchedulerConfig(maximum_jobs_per_frame=2)
        )
        for sequence, now in enumerate(
            (1_010_000_000, 1_110_000_000, 1_210_000_000), 1
        ):
            scheduler.submit(ScheduledFrame(sequence, now - 1_000_000, None))
            roles = scheduler.schedule(now, candidate_present=True).roles
            self.assertFalse(
                ({"refine", "surface"} & set(roles)) and "search" not in roles
            )
            self.assertLessEqual(len(roles), 2)

    def test_overload_disables_optional_models_before_obstacle(self) -> None:
        config = ComputeSchedulerConfig(degrade_after_misses=1, critical_after_misses=2)
        scheduler = AdaptiveComputeScheduler(config)
        self.assertEqual(scheduler.observe_cycle(101.0), "degraded")
        self.assertEqual(scheduler.observe_cycle(101.0), "critical")
        scheduler.submit(ScheduledFrame(1, 1_000_000_000, None))
        decision = scheduler.schedule(1_010_000_000, candidate_present=True)
        self.assertEqual(decision.roles, ("obstacle", "search"))
        rates = scheduler.report()["active_rates_fps"]
        self.assertEqual(rates["obstacle"], 15.0)
        self.assertEqual(rates["refine"], 0.0)
        self.assertEqual(rates["surface"], 0.0)

    def test_leaf_is_atomic_with_surface_and_search_runs_next_cycle(self) -> None:
        scheduler = AdaptiveComputeScheduler(ComputeSchedulerConfig(
            nominal_fps=(15.0, 10.0, 0.0, 5.0, 5.0),
            degraded_fps=(15.0, 7.5, 0.0, 2.0, 2.0),
            critical_fps=(15.0, 5.0, 0.0, 0.0, 0.0),
        ))
        scheduler.submit(ScheduledFrame(1, 1_000_000_000, None))
        first = scheduler.schedule(1_001_000_000, candidate_present=False)
        self.assertEqual(first.roles, ("obstacle", "leaf", "surface"))
        scheduler.submit(ScheduledFrame(2, 1_101_000_000, None))
        second = scheduler.schedule(1_102_000_000, candidate_present=False)
        self.assertEqual(second.roles, ("obstacle", "search"))
        for decision in (first, second):
            self.assertEqual("leaf" in decision.roles, "surface" in decision.roles)

    def test_stale_frame_is_dropped_instead_of_queued(self) -> None:
        scheduler = AdaptiveComputeScheduler(
            ComputeSchedulerConfig(maximum_input_age_ms=20.0)
        )
        scheduler.submit(ScheduledFrame(1, 1_000_000_000, None))
        decision = scheduler.schedule(1_021_000_000, candidate_present=False)
        self.assertTrue(decision.stale_frame_dropped)
        self.assertIsNone(decision.frame)
        self.assertEqual(decision.roles, ())

    def test_high_speed_suppresses_auxiliary_work_but_preserves_obstacle_search(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(
            1,
            1_000_000_000,
            None,
            vehicle_speed_mps=1.2,
            speed_sample_monotonic_ns=1_000_000_000,
        ))
        decision = scheduler.schedule(1_001_000_000, candidate_present=True)
        self.assertEqual(decision.roles, ("obstacle", "search"))
        self.assertTrue(decision.optional_models_suppressed_for_speed)
        self.assertFalse(decision.speed_sample_stale)
        self.assertEqual(decision.vehicle_speed_mps, 1.2)
        self.assertEqual(decision.required_obstacle_fps, 15.0)
        self.assertFalse(decision.motion_authorized)
        report = scheduler.report()
        self.assertEqual(report["schema"], "cleaner.vision-compute-scheduler/1.1")
        self.assertEqual(report["statistics"]["speed_suppressed_cycles"], 1)

    def test_speed_raises_obstacle_rate_and_exposes_spatial_sampling_violation(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(
            1, 1_000_000_000, None,
            vehicle_speed_mps=2.0,
            speed_sample_monotonic_ns=1_000_000_000,
        ))
        first = scheduler.schedule(1_001_000_000, candidate_present=False)
        self.assertEqual(first.required_obstacle_fps, 20.0)
        self.assertIsNone(first.obstacle_spatial_sampling_met)
        scheduler.submit(ScheduledFrame(
            2, 1_060_000_000, None,
            vehicle_speed_mps=2.0,
            speed_sample_monotonic_ns=1_060_000_000,
        ))
        second = scheduler.schedule(1_061_000_000, candidate_present=False)
        self.assertIn("obstacle", second.roles)
        self.assertAlmostEqual(second.obstacle_distance_since_last_sample_m, 0.12)
        self.assertFalse(second.obstacle_spatial_sampling_met)
        report = scheduler.report()
        self.assertEqual(report["active_rates_fps"]["obstacle"], 20.0)
        self.assertEqual(
            report["statistics"]["obstacle_spatial_sampling_violations"], 1
        )

    def test_stale_speed_suppresses_optional_work_and_is_audited(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(
            1, 1_000_000_000, None,
            vehicle_speed_mps=0.1,
            speed_sample_monotonic_ns=800_000_000,
        ))
        decision = scheduler.schedule(1_001_000_000, candidate_present=True)
        self.assertEqual(decision.roles, ("obstacle", "search"))
        self.assertTrue(decision.speed_sample_stale)
        self.assertTrue(decision.optional_models_suppressed_for_speed)
        self.assertEqual(decision.speed_sample_age_ms, 201.0)
        self.assertEqual(decision.required_obstacle_fps, 50.0)
        self.assertEqual(decision.obstacle_rate_speed_assumption_mps, 5.0)
        self.assertFalse(decision.obstacle_spatial_sampling_met)
        self.assertEqual(scheduler.report()["active_rates_fps"]["obstacle"], 50.0)

    def test_low_speed_keeps_candidate_refinement_available(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        scheduler.submit(ScheduledFrame(
            1, 1_000_000_000, None,
            vehicle_speed_mps=0.2,
            speed_sample_monotonic_ns=1_000_000_000,
        ))
        decision = scheduler.schedule(1_001_000_000, candidate_present=True)
        self.assertEqual(decision.roles, ("obstacle", "search", "refine"))
        self.assertFalse(decision.optional_models_suppressed_for_speed)

    def test_speed_metadata_and_policy_limits_fail_closed(self) -> None:
        scheduler = AdaptiveComputeScheduler()
        with self.assertRaisesRegex(ValueError, "supplied together"):
            scheduler.submit(ScheduledFrame(
                1, 1_000_000_000, None, vehicle_speed_mps=0.2
            ))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            scheduler.submit(ScheduledFrame(
                1, 1_000_000_000, None,
                vehicle_speed_mps=6.0,
                speed_sample_monotonic_ns=1_000_000_000,
            ))
        with self.assertRaisesRegex(ValueError, "must not follow"):
            scheduler.submit(ScheduledFrame(
                1, 1_000_000_000, None,
                vehicle_speed_mps=0.2,
                speed_sample_monotonic_ns=1_000_000_001,
            ))
        with self.assertRaisesRegex(ValueError, "speed limits"):
            ComputeSchedulerConfig(maximum_obstacle_travel_per_sample_m=0.0).validate()

    @unittest.skipUnless(os.name == "nt", "candidate host artifacts use Windows paths")
    def test_candidate_bundle_has_no_false_qualification(self) -> None:
        root = Path(__file__).resolve().parents[1]
        payload = json.loads(
            (root / "config" / "candidate_model_set_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(payload["status"], "candidates_not_deployable")
        self.assertEqual(
            {model["role"] for model in payload["models"]},
            {"obstacle", "search", "refine", "surface"},
        )
        self.assertTrue(all(value is False for value in payload["qualification"].values()))
        self.assertEqual(
            payload["scheduler_hypothesis"]["status"],
            "must_be_replaced_by_s100p_qwen_concurrency_measurement",
        )
        speed_policy = payload["scheduler_hypothesis"]["speed_policy"]
        self.assertEqual(
            speed_policy["status"],
            "development_limits_must_be_replaced_by_target_vehicle_validation",
        )
        self.assertEqual(speed_policy["maximum_auxiliary_speed_mps"], 0.6)
        self.assertEqual(speed_policy["maximum_speed_sample_age_ms"], 150.0)
        self.assertEqual(speed_policy["maximum_obstacle_travel_per_sample_m"], 0.1)
        self.assertEqual(speed_policy["maximum_supported_speed_mps"], 5.0)
        self.assertEqual(
            speed_policy["stale_speed_behavior"],
            "suppress_optional_models_and_request_obstacle_rate_for_maximum_supported_speed",
        )
        self.assertFalse(speed_policy["target_vehicle_qualified"])
        optional = json.loads(
            (root / "config" / "optional_leaf_coverage_candidate_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(optional["role"], "leaf_coverage")
        self.assertEqual(optional["semantic_alignment"]["qualified_use"], "fallen_leaf_patch_pretraining")
        self.assertFalse(optional["semantic_alignment"]["release_leaf_coverage_qualified"])
        self.assertTrue(all(value is False for value in optional["qualification"].values()))
        model = Path(optional["host_source"])
        verification = Path(optional["verification"]["path"])
        self.assertEqual(model.stat().st_size, optional["bytes"])
        self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(), optional["sha256"])
        self.assertEqual(verification.stat().st_size, optional["verification"]["bytes"])
        self.assertEqual(
            hashlib.sha256(verification.read_bytes()).hexdigest(),
            optional["verification"]["sha256"],
        )


if __name__ == "__main__":
    unittest.main()
