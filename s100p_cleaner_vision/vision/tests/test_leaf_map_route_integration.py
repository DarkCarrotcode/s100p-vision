from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import numpy as np

from cleaner_vision.backends.binary_semantic_candidate_backend import (
    BinarySemanticCandidateBackend,
)
from cleaner_vision.compute_scheduler import (
    AdaptiveComputeScheduler,
    ComputeSchedulerConfig,
)
from cleaner_vision.map_bridge import (
    MappingPolicy,
    PromotionEvidence,
    VisionMapBridge,
    build_route_planning_preview_bundle,
)
from cleaner_vision.multimodel_runtime import MultiModelCycleRunner
from cleaner_vision.pipeline import VisionPipeline
from cleaner_vision.preview_bridge import build_clean_point_preview_request
from cleaner_vision.protocol import ModelInfo, Position
from cleaner_vision.tracker import CandidateDetection, IouTracker
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.mapping import GridConfig, SemanticOccupancyGrid
from cleaner_vision.vendor_runtime.planning import PlannerConfig


class _DetectionBackend:
    def __init__(self, name: str, digest: str, candidates: list[CandidateDetection]) -> None:
        self.model_info = ModelInfo(name, "test", 640, 640, "fake", digest)
        self.candidates = candidates

    def predict(self, _image):
        return list(self.candidates), {
            "preprocess": 0.1, "inference": 0.2, "postprocess": 0.1,
        }


class _LeafProbabilityBackend:
    model_info = ModelInfo("leaf", "test", 640, 384, "fake", "c" * 64)

    def predict(self, _image):
        probability = np.zeros((480, 640), dtype=np.float32)
        probability[280:320, 270:310] = 0.9
        return probability, {"total": 0.4}


class _SurfaceBackend:
    model_info = ModelInfo("surface", "test", 640, 384, "fake", "d" * 64)

    def predict(self, _image):
        return np.ones((480, 640), dtype=np.float32) * 0.9, {"total": 0.3}


class _ClassLocalizer:
    def locate(self, detection, **_kwargs):
        if detection.class_name == "fallen_leaf_patch":
            return Position(True, "map", 5.0, 0.0, 0.0, "ground+pose", 0.95)
        if detection.class_name == "static_obstacle":
            return Position(True, "map", 3.0, 0.0, 0.0, "ground+pose", 0.95)
        return Position.invalid("no_candidate")


class LeafMapRouteIntegrationTests(unittest.TestCase):
    def test_leaf_polygon_to_obstacle_avoiding_energy_route_and_0102_preview(self) -> None:
        localizer = _ClassLocalizer()
        search = VisionPipeline(
            _DetectionBackend("search", "a" * 64, []),
            source="recorded_front", frame_id="optical",
            tracker=IouTracker(starting_id=1), allowed_classes={0: "litter"},
            localizer=localizer,
        )
        obstacle = VisionPipeline(
            _DetectionBackend("obstacle", "b" * 64, [
                CandidateDetection(0, "static_obstacle", 0.95, (300, 180, 350, 350))
            ]),
            source="recorded_front", frame_id="optical",
            tracker=IouTracker(starting_id=2_000_001),
            allowed_classes={0: "static_obstacle"}, localizer=localizer,
        )
        leaf_backend = BinarySemanticCandidateBackend(
            _LeafProbabilityBackend(), class_id=1,
            class_name="fallen_leaf_patch", confidence=0.65,
            minimum_component_area_px=400,
        )
        leaf = VisionPipeline(
            leaf_backend, source="recorded_front", frame_id="optical",
            tracker=IouTracker(starting_id=1_000_001),
            allowed_classes={1: "fallen_leaf_patch"}, localizer=localizer,
        )
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
            static_confirmation_hits=1, litter_confirmation_hits=2,
        ))
        bridge = VisionMapBridge(grid, MappingPolicy(
            candidate_litter_classes=frozenset({"litter", "fallen_leaf_patch"}),
            static_obstacle_classes=frozenset({"static_obstacle"}),
            dynamic_obstacle_classes=frozenset(),
            # This integration test intentionally runs three Python/NumPy cycles
            # and sleeps between them.  Keep the test clock budget explicit and
            # bounded so a loaded Windows runner does not trip the production
            # default (250 ms) before the synthetic event reaches the map.
            maximum_event_age_ms=2_000.0,
        ))
        scheduler = AdaptiveComputeScheduler(ComputeSchedulerConfig(
            nominal_fps=(15.0, 10.0, 0.0, 5.0, 5.0),
            degraded_fps=(15.0, 7.5, 0.0, 2.0, 2.0),
            critical_fps=(15.0, 5.0, 0.0, 0.0, 0.0),
        ))
        runner = MultiModelCycleRunner(
            search_pipeline=search,
            obstacle_pipeline=obstacle,
            leaf_pipeline=leaf,
            surface_backend=_SurfaceBackend(),
            map_bridge=bridge,
            scheduler=scheduler,
            search_classes={0: "litter"},
            obstacle_classes={0: "static_obstacle"},
            leaf_classes={1: "fallen_leaf_patch"},
            static_classes=frozenset({"static_obstacle"}),
            dynamic_classes=frozenset(),
        )

        first_capture = time.monotonic_ns()
        cycles = []
        for sequence in range(3):
            capture = first_capture + sequence * 110_000_000
            # MultiModelCycleRunner deliberately samples the monotonic clock for
            # scheduling and publication-age checks.  Bind that clock to the
            # synthetic capture cadence so this integration contract does not
            # depend on host load or wall-clock sleeps.
            with patch("time.monotonic_ns", return_value=capture):
                cycles.append(runner.process(
                    "recorded.png", image_width=640, image_height=480,
                    frame_seq=sequence, capture_monotonic_ns=capture,
                ))
        self.assertEqual(cycles[0]["roles"], ["obstacle", "leaf", "surface"])
        self.assertEqual(cycles[1]["roles"], ["obstacle", "search"])
        self.assertEqual(cycles[2]["roles"], ["obstacle", "leaf", "surface"])
        self.assertEqual(cycles[2]["map"]["accepted"], {
            "candidate_litter": 1, "static_obstacle": 1, "dynamic_obstacle": 0,
        })
        self.assertEqual(cycles[2]["leaf_surface_gate"]["accepted"], 1)
        leaf_detection = cycles[2]["events"]["leaf"]["detections"][0]
        self.assertEqual(leaf_detection["track_id"], "track-1000001")
        self.assertGreaterEqual(len(leaf_detection["polygon_xy_px"]), 3)

        latest_capture = cycles[2]["capture_monotonic_ns"]
        target = bridge.promote_candidate(PromotionEvidence(
            target_id="track-1000001",
            class_name="fallen_leaf_patch",
            model_sha256="c" * 64,
            observation_capture_monotonic_ns=latest_capture,
            verified_monotonic_ns=latest_capture + 10_000_000,
            x_m=5.0, y_m=0.0,
            position_method="ground+pose", position_std_m=0.05,
            traversable_surface=True,
            within_cleaner_capacity=True,
            hazard_clear=True,
            verification_source="integration_test_same_frame_gates",
        ), radius_m=0.25)
        route_bundle = build_route_planning_preview_bundle(
            grid, Pose2D(0.5, 0.0, 0.0),
            planner_config=PlannerConfig(
                obstacle_probability=0.62,
                vehicle_radius_m=0.1,
                safety_margin_m=0.1,
                extra_clearance_m=0.05,
                minimum_litter_observations=2,
                cleaning_radius_m=0.2,
                route_search_mode="exact",
                route_exact_max_targets=4,
                cruise_speed_mps=0.8,
            ),
        )
        route = route_bundle["energy_route_preview"]
        self.assertEqual(route["summary"]["visited_targets"], 1)
        self.assertGreater(route["summary"]["estimated_energy_wh"], 0.0)
        self.assertGreater(route["summary"]["estimated_time_s"], 0.0)
        self.assertGreater(route["controller_commands_withheld"], 0)
        waypoints = route["legs"][0]["waypoints_xy_m"]
        self.assertGreater(max(abs(point[1]) for point in waypoints), 0.15)
        self.assertFalse(route["execute"])
        self.assertFalse(route["motion_authorized"])
        controller = route_bundle["controller_primitive_preview"]
        route_request = route_bundle["follow_route_preview_request"]
        self.assertEqual(route_bundle["route_id"], route["plan_id"])
        self.assertEqual(route_bundle["route_id"], controller["route_id"])
        self.assertEqual(
            route_bundle["route_id"],
            route_request["plan"]["actions"][0]["parameters"]["route_id"],
        )
        self.assertEqual(route_bundle["full_plan_sha256"], route["full_plan_sha256"])
        self.assertEqual(
            route_bundle["full_plan_sha256"], controller["full_plan_sha256"]
        )
        primitive_actions = [item["action"] for item in controller["primitives"]]
        self.assertIn("turn", primitive_actions)
        self.assertIn("drive", primitive_actions)
        self.assertIn("set_cleaner", primitive_actions)
        self.assertIn("target_reached", primitive_actions)
        self.assertEqual(primitive_actions[-1], "stop")
        self.assertFalse(route_request["execute"])
        self.assertFalse(route_request["confirmed"])
        self.assertFalse(route_bundle["motion_authorized"])
        self.assertIsNone(route_bundle["dispatch"])

        request = build_clean_point_preview_request(
            target,
            now_monotonic_ns=latest_capture + 20_000_000,
            minimum_score=0.7,
            maximum_position_std_m=0.1,
            maximum_age_ms=100.0,
        )
        self.assertEqual(request["plan"]["actions"][0]["action"], "clean_point")
        self.assertEqual(request["plan"]["actions"][0]["parameters"]["frame"], "map")
        self.assertFalse(request["execute"])


if __name__ == "__main__":
    unittest.main()
