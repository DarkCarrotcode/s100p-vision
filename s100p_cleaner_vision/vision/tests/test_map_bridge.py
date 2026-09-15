import unittest

from cleaner_vision.map_bridge import (
    MappingPolicy,
    PromotionEvidence,
    VisionMapBridge,
    build_energy_route_preview,
)
from cleaner_vision.speed_governor import PerceptionSpeedGovernor, SpeedGovernorConfig
from cleaner_vision.protocol import (
    Detection, FrameDetections, ImageInfo, ModelInfo, Position, Timing,
)
from cleaner_vision.obstacle_footprint import ObstacleFootprint, ObstacleFootprintFrame
from cleaner_vision.dynamic_tracking import DynamicObstacleTracker, DynamicTrackerConfig
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.mapping import GridConfig, SemanticOccupancyGrid
from cleaner_vision.vendor_runtime.planning import PlannerConfig


MODEL_SHA = "a" * 64
CLASSES = {0: "litter", 1: "static_obstacle", 2: "fallen_leaf_patch"}


def _detection(
    track: int, class_id: int, position: Position, *, score: float = 0.9
) -> Detection:
    return Detection(
        track_id=f"track-{track:06d}",
        class_id=class_id,
        class_name=CLASSES[class_id],
        score=score,
        bbox_xyxy_px=(10.0, 10.0, 30.0, 30.0),
        bbox_xyxy_norm=(10 / 640, 10 / 480, 30 / 640, 30 / 480),
        position=position,
    )


def _event(seq: int, capture_ns: int, detections: tuple[Detection, ...]) -> FrameDetections:
    return FrameDetections(
        source="recorded_front",
        frame_id="camera_front_optical_frame",
        frame_seq=seq,
        capture_monotonic_ns=capture_ns,
        publish_monotonic_ns=capture_ns + 1_000,
        image=ImageInfo(640, 480),
        model=ModelInfo("test", "test", 640, 640, "test", MODEL_SHA),
        detections=detections,
        timing_ms=Timing(0, 0, 0, 0, 0),
    )


class VisionMapBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=2, litter_confirmation_hits=2,
        ))
        self.policy = MappingPolicy(
            candidate_litter_classes=frozenset({"litter"}),
            static_obstacle_classes=frozenset({"static_obstacle"}),
            dynamic_obstacle_classes=frozenset(),
        )
        self.bridge = VisionMapBridge(self.grid, self.policy)

    def test_invalid_2d_detection_never_mutates_map(self) -> None:
        event = _event(0, 1_000_000_000, (
            _detection(1, 0, Position.invalid("no_calibration")),
        ))
        report = self.bridge.ingest(
            event, now_monotonic_ns=1_000_002_000, allowed_classes=CLASSES
        )
        self.assertEqual(report["ignored"], {"position_invalid": 1})
        self.assertEqual(float(self.grid.litter_score.max()), 0.0)
        self.assertEqual(float(self.grid.candidate_litter_score.max()), 0.0)
        self.assertFalse(report["motion_authorized"])

    def test_candidate_promotion_and_energy_route_are_preview_only(self) -> None:
        latest_capture = 0
        for seq, capture in enumerate((1_000_000_000, 1_500_000_000)):
            latest_capture = capture
            event = _event(seq, capture, (
                _detection(1, 0, Position(
                    True, "map", 5.0, 0.0, 0.0, "rgbd_tf", 0.95
                )),
                _detection(2, 1, Position(
                    True, "map", 3.0, 0.0, 0.0, "rgbd_tf", 0.95
                )),
            ))
            report = self.bridge.ingest(
                event, now_monotonic_ns=capture + 2_000, allowed_classes=CLASSES
            )
            self.assertFalse(report["free_space_inferred"])

        target = self.bridge.promote_candidate(PromotionEvidence(
            target_id="track-000001",
            class_name="litter",
            model_sha256=MODEL_SHA,
            observation_capture_monotonic_ns=latest_capture,
            verified_monotonic_ns=1_600_000_000,
            x_m=5.0,
            y_m=0.0,
            position_method="rgbd_tf",
            position_std_m=0.05,
            traversable_surface=True,
            within_cleaner_capacity=True,
            hazard_clear=True,
            verification_source="synthetic_near_field_gate_v1",
        ), radius_m=0.25)
        self.assertEqual(target.status, "selected")
        obstacle = self.grid.world_to_cell(3.0, 0.0)
        between = self.grid.world_to_cell(2.0, 0.0)
        self.assertGreater(float(self.grid.probabilities(False)[obstacle]), 0.62)
        self.assertEqual(float(self.grid.static_log_odds[between]), 0.0)

        preview = build_energy_route_preview(
            self.grid,
            Pose2D(0.5, 0.0, 0.0),
            planner_config=PlannerConfig(
                obstacle_probability=0.62,
                vehicle_radius_m=0.1,
                safety_margin_m=0.1,
                extra_clearance_m=0.05,
                minimum_litter_observations=2,
                cleaning_radius_m=0.2,
                route_search_mode="exact",
                route_exact_max_targets=4,
            ),
        )
        self.assertEqual(preview["summary"]["visited_targets"], 1)
        self.assertFalse(preview["execute"])
        self.assertFalse(preview["motion_authorized"])
        self.assertIsNone(preview["dispatch"])
        self.assertGreater(preview["controller_commands_withheld"], 0)
        self.assertNotIn("commands", preview)
        self.assertGreater(preview["summary"]["estimated_energy_wh"], 0.0)

    def test_speed_governor_caps_route_and_unqualified_gate_withholds_zero(self) -> None:
        row, col = self.grid.world_to_cell(4.0, 0.0)
        self.grid.litter_score[row, col] = 0.9
        self.grid.litter_hits[row, col] = 2
        governor = PerceptionSpeedGovernor(SpeedGovernorConfig(
            perception_rate_hz=7.5,
            perception_p99_s=0.144,
            command_latency_s=0.15,
            braking_deceleration_mps2=0.8,
            fixed_clearance_m=0.6,
            maximum_cruise_speed_mps=1.2,
            maximum_observation_age_s=0.25,
            provenance={},
        ))
        decision = governor.decide(
            nearest_obstacle_distance_m=2.0,
            obstacle_closing_speed_mps=0.4,
            observation_age_s=0.05,
            camera_calibration_qualified=False,
            perception_profile_qualified=False,
            braking_profile_qualified=False,
            independent_collision_sensor_ready=False,
        )
        preview = build_energy_route_preview(
            self.grid,
            Pose2D(0.5, 0.0, 0.0),
            planner_config=PlannerConfig(
                minimum_litter_observations=2,
                vehicle_radius_m=0.1,
                safety_margin_m=0.1,
                cruise_speed_mps=1.2,
            ),
            speed_governor_decision=decision,
        )
        self.assertLessEqual(
            preview["speed_profile"]["cruise_speed_mps"],
            decision.engineering_preview_speed_cap_mps,
        )
        self.assertEqual(preview["controller_speed_cap_mps"], 0.0)
        self.assertFalse(preview["speed_governor"]["ready_for_external_motion_gate"])
        self.assertFalse(preview["motion_authorized"])
        self.assertIn(
            "speed_governor_decision_sha256",
            preview["speed_profile"]["provenance"],
        )

    def test_speed_governor_zero_cap_refuses_route_preview(self) -> None:
        governor = PerceptionSpeedGovernor(SpeedGovernorConfig(
            7.5, 0.144, 0.15, 0.8, 0.6, 1.2, 0.25, {}
        ))
        decision = governor.decide(
            nearest_obstacle_distance_m=None,
            obstacle_closing_speed_mps=0.0,
            observation_age_s=0.0,
            camera_calibration_qualified=False,
            perception_profile_qualified=False,
            braking_profile_qualified=False,
            independent_collision_sensor_ready=False,
        )
        with self.assertRaisesRegex(ValueError, "forbids"):
            build_energy_route_preview(
                self.grid, Pose2D(0.5, 0.0, 0.0),
                speed_governor_decision=decision,
            )

    def test_promotion_must_bind_latest_model_and_observation(self) -> None:
        capture = 1_000_000_000
        self.bridge.ingest(
            _event(0, capture, (_detection(1, 0, Position(
                True, "map", 5.0, 0.0, 0.0, "rgbd_tf", 0.95
            )),)),
            now_monotonic_ns=capture + 2_000,
            allowed_classes=CLASSES,
        )
        evidence = PromotionEvidence(
            "track-000001", "litter", "b" * 64, capture, capture + 1_000,
            5.0, 0.0, "rgbd_tf", 0.05,
            True, True, True, "synthetic_gate",
        )
        with self.assertRaisesRegex(ValueError, "does not bind"):
            self.bridge.promote_candidate(evidence, radius_m=0.2)

    def test_low_score_search_candidate_cannot_be_promoted(self) -> None:
        latest_capture = 0
        for seq, capture in enumerate((1_000_000_000, 1_500_000_000)):
            latest_capture = capture
            self.bridge.ingest(
                _event(seq, capture, (_detection(
                    1, 0, Position(
                        True, "map", 5.0, 0.0, 0.0, "rgbd_tf", 0.95
                    ),
                    score=0.071,
                ),)),
                now_monotonic_ns=capture + 2_000,
                allowed_classes=CLASSES,
            )
        with self.assertRaisesRegex(ValueError, "promotion threshold"):
            self.bridge.promote_candidate(PromotionEvidence(
                target_id="track-000001",
                class_name="litter",
                model_sha256=MODEL_SHA,
                observation_capture_monotonic_ns=latest_capture,
                verified_monotonic_ns=1_600_000_000,
                x_m=5.0,
                y_m=0.0,
                position_method="rgbd_tf",
                position_std_m=0.05,
                traversable_surface=True,
                within_cleaner_capacity=True,
                hazard_clear=True,
                verification_source="synthetic_all_other_gates_true",
            ), radius_m=0.25)

    def test_external_hazard_claim_cannot_override_internal_obstacle_clearance(self) -> None:
        latest_capture = 0
        for seq, capture in enumerate((1_000_000_000, 1_500_000_000)):
            latest_capture = capture
            self.bridge.ingest(
                _event(seq, capture, (_detection(
                    1, 0, Position(
                        True, "map", 5.0, 0.0, 0.0, "rgbd_tf", 0.95
                    ),
                ),)),
                now_monotonic_ns=capture + 2_000,
                allowed_classes=CLASSES,
            )
        self.grid.update_obstacle_endpoints(
            [(5.4, 0.0)], dynamic=False, label="static_obstacle",
            score=0.9, timestamp_s=1.6,
        )
        self.grid.update_obstacle_endpoints(
            [(5.4, 0.0)], dynamic=False, label="static_obstacle",
            score=0.9, timestamp_s=1.7,
        )
        with self.assertRaisesRegex(ValueError, "internal obstacle clearance"):
            self.bridge.promote_candidate(PromotionEvidence(
                target_id="track-000001",
                class_name="litter",
                model_sha256=MODEL_SHA,
                observation_capture_monotonic_ns=latest_capture,
                verified_monotonic_ns=1_800_000_000,
                x_m=5.0,
                y_m=0.0,
                position_method="rgbd_tf",
                position_std_m=0.05,
                traversable_surface=True,
                within_cleaner_capacity=True,
                hazard_clear=True,
                verification_source="synthetic_false_external_hazard_claim",
            ), radius_m=0.25)

    def test_strict_obstacle_policy_requires_bound_multicontact_footprint(self) -> None:
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=1, litter_confirmation_hits=2,
        ))
        bridge = VisionMapBridge(grid, MappingPolicy(
            candidate_litter_classes=frozenset({"litter"}),
            static_obstacle_classes=frozenset({"static_obstacle"}),
            dynamic_obstacle_classes=frozenset(),
            require_obstacle_footprints=True,
        ))
        capture = 1_000_000_000
        event = _event(0, capture, (_detection(
            2, 1, Position(True, "map", 3.0, 0.0, 0.0, "bbox_center", 0.95)
        ),))
        rejected = bridge.ingest(
            event, now_monotonic_ns=capture + 2_000, allowed_classes=CLASSES
        )
        self.assertEqual(rejected["ignored"], {"required_obstacle_footprint_missing": 1})
        self.assertEqual(float(grid.static_log_odds.max()), 0.0)

        footprint = ObstacleFootprintFrame(
            event.source, event.frame_id, event.frame_seq + 1, capture + 100_000_000,
            MODEL_SHA,
            (ObstacleFootprint(
                "track-000002", 1, "static_obstacle", 0.9, False,
                ((2.8, -0.3), (3.0, 0.0), (2.8, 0.3)),
                "segmentation_lower_envelope+ground_intersection+pose_exact", 0.9,
            ),),
        )
        next_event = _event(1, capture + 100_000_000, (_detection(
            2, 1, Position.invalid("center_not_required")
        ),))
        accepted = bridge.ingest(
            next_event,
            now_monotonic_ns=capture + 100_002_000,
            allowed_classes=CLASSES,
            obstacle_footprints=footprint,
        )
        self.assertEqual(accepted["accepted"]["static_obstacle"], 1)
        self.assertGreater(float(grid.static_log_odds.max()), 0.0)
        self.assertFalse(accepted["free_space_inferred"])

    def test_multimodel_events_commit_one_capture_frame_once(self) -> None:
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=1, litter_confirmation_hits=2,
        ))
        bridge = VisionMapBridge(grid, MappingPolicy(
            candidate_litter_classes=frozenset({"litter"}),
            static_obstacle_classes=frozenset({"static_obstacle"}),
            dynamic_obstacle_classes=frozenset(),
            require_obstacle_footprints=True,
        ))
        capture = 2_000_000_000
        search = _event(8, capture, (_detection(
            1, 0, Position(True, "map", 5.0, 0.0, 0.0, "ground+pose", 0.9)
        ),))
        obstacle = FrameDetections(
            source=search.source, frame_id=search.frame_id,
            frame_seq=search.frame_seq, capture_monotonic_ns=capture,
            publish_monotonic_ns=capture + 1_500,
            image=search.image,
            model=ModelInfo("obstacle", "test", 640, 640, "test", "b" * 64),
            detections=(_detection(2, 1, Position.invalid("footprint_sidecar")),),
            timing_ms=Timing(0, 0, 0, 0, 0),
        )
        footprints = ObstacleFootprintFrame(
            obstacle.source, obstacle.frame_id, obstacle.frame_seq, capture, "b" * 64,
            (ObstacleFootprint(
                "track-000002", 1, "static_obstacle", 0.9, False,
                ((2.8, -0.3), (3.0, 0.0), (2.8, 0.3)),
                "segmentation_lower_envelope+ground_intersection+pose_exact", 0.9,
            ),),
        )
        report = bridge.ingest_multimodel(
            search_event=search,
            obstacle_event=obstacle,
            now_monotonic_ns=capture + 2_000,
            search_allowed_classes={0: "litter"},
            obstacle_allowed_classes={1: "static_obstacle"},
            obstacle_footprints=footprints,
        )
        self.assertEqual(report["schema"], "cleaner.vision-multimodel-map-ingest/1.0")
        self.assertEqual(report["accepted"], {
            "candidate_litter": 1, "static_obstacle": 1, "dynamic_obstacle": 0,
        })
        self.assertEqual(report["model_lineage"], {
            "search": MODEL_SHA, "obstacle": "b" * 64,
        })
        self.assertGreater(float(grid.candidate_litter_score.max()), 0.0)
        self.assertGreater(float(grid.static_log_odds.max()), 0.0)

    def test_search_leaf_and_obstacle_commit_as_one_atomic_frame(self) -> None:
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=1, litter_confirmation_hits=2,
        ))
        bridge = VisionMapBridge(grid, MappingPolicy(
            candidate_litter_classes=frozenset({"litter", "fallen_leaf_patch"}),
            static_obstacle_classes=frozenset({"static_obstacle"}),
            dynamic_obstacle_classes=frozenset(),
        ))
        capture = 3_000_000_000
        search = _event(9, capture, (_detection(
            1, 0, Position(True, "map", 5.0, -0.4, 0.0, "ground+pose", 0.9)
        ),))
        leaf = FrameDetections(
            search.source, search.frame_id, search.frame_seq, capture, capture + 1200,
            search.image,
            ModelInfo("leaf", "test", 640, 384, "test", "c" * 64),
            (_detection(
                3, 2, Position(True, "map", 5.0, 0.4, 0.0, "ground+pose", 0.9)
            ),),
            Timing(0, 0, 0, 0, 0),
        )
        obstacle = FrameDetections(
            search.source, search.frame_id, search.frame_seq, capture, capture + 1500,
            search.image,
            ModelInfo("obstacle", "test", 640, 640, "test", "b" * 64),
            (_detection(
                2, 1, Position(True, "map", 3.0, 0.0, 0.0, "ground+pose", 0.9)
            ),),
            Timing(0, 0, 0, 0, 0),
        )
        report = bridge.ingest_multimodel(
            search_event=search,
            leaf_event=leaf,
            obstacle_event=obstacle,
            now_monotonic_ns=capture + 2000,
            search_allowed_classes={0: "litter"},
            leaf_allowed_classes={2: "fallen_leaf_patch"},
            obstacle_allowed_classes={1: "static_obstacle"},
        )
        self.assertEqual(report["accepted"], {
            "candidate_litter": 2, "static_obstacle": 1, "dynamic_obstacle": 0,
        })
        self.assertEqual(report["model_lineage"], {
            "search": MODEL_SHA, "leaf": "c" * 64, "obstacle": "b" * 64,
        })
        with self.assertRaisesRegex(ValueError, "frame_seq must increase"):
            bridge.ingest_multimodel(
                search_event=search, leaf_event=leaf, obstacle_event=obstacle,
                now_monotonic_ns=capture + 3000,
            )

    def test_multimodel_cross_frame_is_rejected_before_map_mutation(self) -> None:
        search = _event(0, 1_000_000_000, ())
        obstacle = FrameDetections(**{
            **_event(1, 1_010_000_000, ()).__dict__,
            "model": ModelInfo("obstacle", "test", 640, 640, "test", "b" * 64),
        })
        with self.assertRaisesRegex(ValueError, "exact same capture frame"):
            self.bridge.ingest_multimodel(
                search_event=search, obstacle_event=obstacle,
                now_monotonic_ns=1_020_000_000,
            )
        self.assertEqual(self.grid.revision, 0)

    def test_dynamic_footprints_generate_replaceable_prediction_corridor(self) -> None:
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=1, litter_confirmation_hits=2,
        ))
        policy = MappingPolicy(
            candidate_litter_classes=frozenset({"litter"}),
            static_obstacle_classes=frozenset(),
            dynamic_obstacle_classes=frozenset({"dynamic_obstacle"}),
            require_obstacle_footprints=True,
        )
        bridge = VisionMapBridge(
            grid, policy,
            dynamic_tracker=DynamicObstacleTracker(
                DynamicTrackerConfig(velocity_smoothing=1.0)
            ),
        )
        for seq, capture, x in ((1, 1_000_000_000, 2.0), (2, 1_500_000_000, 2.5)):
            detection = Detection(
                "track-000009", 0, "dynamic_obstacle", 0.9,
                (10, 10, 30, 30), (10/640, 10/480, 30/640, 30/480),
                Position.invalid("footprint_sidecar"),
            )
            event = FrameDetections(
                "camera", "optical", seq, capture, capture + 1000,
                ImageInfo(640, 480),
                ModelInfo("obstacle", "test", 640, 640, "test", "d" * 64),
                (detection,), Timing(0, 0, 0, 0, 0),
            )
            footprint = ObstacleFootprintFrame(
                "camera", "optical", seq, capture, "d" * 64,
                (ObstacleFootprint(
                    "track-000009", 0, "dynamic_obstacle", 0.9, True,
                    ((x, -0.1), (x, 0.0), (x, 0.1)),
                    "segmentation_lower_envelope+ground_intersection+pose_exact", 0.9,
                ),),
            )
            report = bridge.ingest(
                event, now_monotonic_ns=capture + 2000,
                allowed_classes={0: "dynamic_obstacle"},
                obstacle_footprints=footprint,
            )
        self.assertEqual(len(report["dynamic_tracking"]["predictions"]), 1)
        self.assertGreater(float(grid.dynamic_prediction_log_odds.max()), 0.0)
        self.assertFalse(report["dynamic_tracking"]["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
