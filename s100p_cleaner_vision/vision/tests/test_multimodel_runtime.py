import unittest
import time

import numpy as np

from cleaner_vision.multimodel_runtime import (
    MultiModelCycleRunner,
    surface_evidence_for_search,
    surface_evidence_for_leaf_polygons,
)
from cleaner_vision.pipeline import VisionPipeline
from cleaner_vision.protocol import ModelInfo
from cleaner_vision.tracker import CandidateDetection


class _Detector:
    def __init__(self, role, classes, candidates):
        self.model_info = ModelInfo(role, "test", 640, 640, "test", classes[0] * 64)
        self.candidates = candidates
        self.calls = 0

    def predict(self, _image):
        self.calls += 1
        return list(self.candidates), {"preprocess": 1, "inference": 2, "postprocess": 1}


class _Surface:
    model_info = ModelInfo("surface", "test", 640, 384, "test", "d" * 64)

    def predict(self, _image):
        probability = np.ones((480, 640), dtype=np.float32) * 0.9
        return probability, {"total": 3.0}


class MultiModelRuntimeTests(unittest.TestCase):
    def _runner(self):
        search_backend = _Detector("search", ("a",), [
            CandidateDetection(0, "litter", 0.8, (100, 100, 200, 220))
        ])
        obstacle_backend = _Detector("obstacle", ("b",), [])
        refine_backend = _Detector("refine", ("c",), [
            CandidateDetection(0, "candidate_plastic", 0.9, (105, 105, 198, 218))
        ])
        runner = MultiModelCycleRunner(
            search_pipeline=VisionPipeline(
                search_backend, source="camera", frame_id="optical",
                allowed_classes={0: "litter"},
            ),
            obstacle_pipeline=VisionPipeline(
                obstacle_backend, source="camera", frame_id="optical",
                allowed_classes={0: "static_obstacle"},
            ),
            refine_pipeline=VisionPipeline(
                refine_backend, source="camera", frame_id="optical",
                allowed_classes={0: "candidate_plastic"},
            ),
            surface_backend=_Surface(),
        )
        return runner, search_backend, obstacle_backend, refine_backend

    def test_cycle_uses_same_frame_search_anchor_for_alternating_auxiliary(self):
        runner, search, obstacle, refine = self._runner()
        first = runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(first["roles"], ["obstacle", "search"])
        time.sleep(0.08)
        second = runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=2, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(second["roles"], ["obstacle", "search", "refine"])
        self.assertEqual(second["fusion"]["candidates"][0]["refined_class"], "candidate_plastic")
        time.sleep(0.08)
        third = runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=3, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(third["roles"], ["obstacle", "search", "surface"])
        self.assertTrue(third["fusion"]["candidates"][0]["traversable_surface"])
        self.assertFalse(third["motion_authorized"])
        self.assertEqual(search.calls, 3)
        self.assertEqual(obstacle.calls, 3)
        self.assertEqual(refine.calls, 1)

    def test_surface_sampling_rejects_wrong_shape_and_counts_exclusion(self):
        runner, *_ = self._runner()
        cycle = runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        event = runner.search_pipeline.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=2, capture_monotonic_ns=time.monotonic_ns(),
        )
        with self.assertRaisesRegex(ValueError, "shape"):
            surface_evidence_for_search(
                event, np.ones((10, 10)), _Surface.model_info
            )
        evidence = surface_evidence_for_search(
            event, np.ones((480, 640)) * 0.8, _Surface.model_info,
            sample_count=9, pixel_valid=lambda u, _v: u <= 150,
        )[0]
        self.assertAlmostEqual(evidence.traversable_probability, 0.8)
        self.assertGreater(evidence.valid_contact_fraction, 0.0)
        self.assertLess(evidence.valid_contact_fraction, 1.0)

    def test_synchronized_high_speed_reaches_cycle_report_and_suppresses_refinement(self):
        runner, _search, _obstacle, refine = self._runner()
        first_capture = time.monotonic_ns()
        runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=first_capture,
            vehicle_speed_mps=1.2,
            speed_sample_monotonic_ns=first_capture,
        )
        # Let both 10 FPS SEARCH and 5 FPS REFINE become due.  At high speed
        # SEARCH remains active while REFINE is deliberately suppressed.
        time.sleep(0.21)
        second_capture = time.monotonic_ns()
        second = runner.process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=2, capture_monotonic_ns=second_capture,
            vehicle_speed_mps=1.2,
            speed_sample_monotonic_ns=second_capture,
        )
        self.assertEqual(second["roles"], ["obstacle", "search"])
        self.assertEqual(refine.calls, 0)
        self.assertEqual(second["speed_policy"]["vehicle_speed_mps"], 1.2)
        self.assertTrue(
            second["speed_policy"]["optional_models_suppressed_for_speed"]
        )
        self.assertFalse(second["motion_authorized"])

    def test_leaf_surface_gate_uses_context_not_optimistic_bottom_edge(self):
        backend = _Detector("leaf", ("c",), [
            CandidateDetection(
                0, "fallen_leaf_patch", 0.9, (100, 100, 200, 220),
                ((100, 100), (200, 100), (200, 220), (100, 220)),
            )
        ])
        event = VisionPipeline(
            backend, source="camera", frame_id="optical",
            allowed_classes={0: "fallen_leaf_patch"},
        ).process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        probability = np.zeros((480, 640), dtype=np.float32)
        probability[219:221, 100:201] = 1.0
        bottom = surface_evidence_for_search(
            event, probability, _Surface.model_info, sample_count=9,
        )[0]
        context = surface_evidence_for_leaf_polygons(
            event, probability, _Surface.model_info, sample_count=257,
        )[0]
        self.assertGreater(bottom.traversable_probability, 0.9)
        self.assertLess(context.traversable_probability, 0.1)

    def test_leaf_surface_gate_reads_visible_ring_around_occluding_leaf_patch(self):
        backend = _Detector("leaf", ("c",), [
            CandidateDetection(
                0, "fallen_leaf_patch", 0.9, (100, 100, 200, 220),
                ((100, 100), (200, 100), (200, 220), (100, 220)),
            )
        ])
        event = VisionPipeline(
            backend, source="camera", frame_id="optical",
            allowed_classes={0: "fallen_leaf_patch"},
        ).process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        probability = np.ones((480, 640), dtype=np.float32)
        probability[100:221, 100:201] = 0.0
        evidence = surface_evidence_for_leaf_polygons(
            event, probability, _Surface.model_info, sample_count=257,
            context_ring_fraction=0.10, context_ring_min_px=6,
            context_ring_max_px=48,
        )[0]
        self.assertGreater(evidence.traversable_probability, 0.99)
        self.assertEqual(evidence.valid_contact_fraction, 1.0)

    def test_leaf_surface_gate_fails_closed_without_polygon(self):
        backend = _Detector("leaf", ("c",), [
            CandidateDetection(0, "fallen_leaf_patch", 0.9, (100, 100, 200, 220))
        ])
        event = VisionPipeline(
            backend, source="camera", frame_id="optical",
            allowed_classes={0: "fallen_leaf_patch"},
        ).process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        evidence = surface_evidence_for_leaf_polygons(
            event, np.ones((480, 640)), _Surface.model_info,
        )[0]
        self.assertEqual(evidence.traversable_probability, 0.0)
        self.assertEqual(evidence.valid_contact_fraction, 0.0)

    def test_leaf_surface_gate_counts_out_of_frame_context_as_invalid(self):
        backend = _Detector("leaf", ("c",), [
            CandidateDetection(
                0, "fallen_leaf_patch", 0.9, (0, 100, 80, 220),
                ((0, 100), (80, 100), (80, 220), (0, 220)),
            )
        ])
        event = VisionPipeline(
            backend, source="camera", frame_id="optical",
            allowed_classes={0: "fallen_leaf_patch"},
        ).process(
            "frame.jpg", image_width=640, image_height=480,
            frame_seq=1, capture_monotonic_ns=time.monotonic_ns(),
        )
        evidence = surface_evidence_for_leaf_polygons(
            event, np.ones((480, 640)), _Surface.model_info,
            sample_count=1024, context_ring_fraction=0.10,
            context_ring_min_px=8, context_ring_max_px=8,
        )[0]
        self.assertGreater(evidence.traversable_probability, 0.99)
        self.assertGreater(evidence.valid_contact_fraction, 0.0)
        self.assertLess(evidence.valid_contact_fraction, 0.80)


if __name__ == "__main__":
    unittest.main()
