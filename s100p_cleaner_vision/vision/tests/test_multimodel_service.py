from __future__ import annotations

import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image
import numpy as np

from cleaner_vision.multimodel_service import (
    build_runner_from_verified_plan,
    run_multimodel_replay,
)
from cleaner_vision.protocol import ModelInfo
from cleaner_vision.map_bridge import MappingPolicy, VisionMapBridge
from cleaner_vision.speed_trace import SPEED_TRACE_SAMPLE_SCHEMA, load_replay_speed_trace
from cleaner_vision.vendor_runtime.mapping import GridConfig, SemanticOccupancyGrid


class _Detector:
    def __init__(self, name: str) -> None:
        self.model_info = ModelInfo(
            name, "test", 640, 640, "fake", hashlib.sha256(name.encode()).hexdigest()
        )

    def predict(self, _image):
        return [], {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}


class _FusedDetector(_Detector):
    class_table = {
        0: "static_obstacle", 1: "dynamic_obstacle", 2: "person",
        3: "vehicle", 4: "animal",
    }


class _Surface:
    def __init__(self, probability: float = 0.9) -> None:
        self.model_info = ModelInfo("surface", "test", 640, 640, "fake", "d" * 64)
        self.probability = probability

    def predict(self, _image):
        return np.ones((640, 640), dtype=np.float32) * self.probability, {"total": 1.0}


class _Leaf:
    def __init__(self) -> None:
        self.model_info = ModelInfo("leaf", "test", 640, 384, "fake", "e" * 64)

    def predict(self, _image):
        probability = np.zeros((640, 640), dtype=np.float32)
        probability[100:130, 200:230] = 0.9
        return probability, {"total": 1.0}


class _CycleRunner:
    def __init__(self, *, authorize: bool = False) -> None:
        self.authorize = authorize
        self.calls = []

    def process(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return {
            "schema": "cleaner.vision-multimodel-cycle/1.0",
            "frame_seq": kwargs["frame_seq"],
            "capture_monotonic_ns": kwargs["capture_monotonic_ns"],
            "roles": ["obstacle", "search"],
            "motion_authorized": self.authorize,
        }


def _plan() -> dict:
    return {
        "models": [
            {
                "role": "obstacle", "task": "yolo_segmentation",
                "class_names": ["static_obstacle", "dynamic_obstacle"],
            },
            {"role": "search", "task": "yolo_detection", "class_names": ["litter"]},
            {
                "role": "refine", "task": "yolo_detection",
                "class_names": ["candidate_plastic", "candidate_pile"],
            },
            {
                "role": "surface", "task": "semantic_binary",
                "class_names": ["nontraversable", "traversable"],
            },
        ]
    }


def _five_role_plan() -> dict:
    plan = _plan()
    plan["models"].insert(3, {
        "role": "leaf", "task": "semantic_binary",
        "class_names": ["background", "fallen_leaf_patch"],
        "confidence": 0.65,
        "minimum_component_area_px": 400,
    })
    plan["leaf_surface_gate"] = {
        "schema": "cleaner.vision-leaf-surface-gate/1.0",
        "sampling_method": "outside_polygon_context_ring",
        "support_semantics": "sweepable_hardscape_context",
        "sample_count": 321,
        "context_ring_fraction": 0.12,
        "context_ring_min_px": 7,
        "context_ring_max_px": 42,
        "minimum_traversable_probability": 0.82,
        "minimum_valid_contact_fraction": 0.73,
    }
    return plan


class MultiModelServiceTests(unittest.TestCase):
    def test_runner_uses_fused_backend_class_table(self) -> None:
        runner = build_runner_from_verified_plan(
            _plan(),
            {
                "obstacle": _FusedDetector("fused"),
                "search": _Detector("search"),
                "refine": _Detector("refine"),
                "surface": _Surface(),
            },
        )
        self.assertEqual(runner.obstacle_classes[2], "person")
        self.assertIn("person", runner.dynamic_classes)
        self.assertIn("static_obstacle", runner.static_classes)

    def test_verified_plan_builds_independent_no_localization_runner(self) -> None:
        runner = build_runner_from_verified_plan(
            _plan(),
            {
                "obstacle": _Detector("obstacle"),
                "search": _Detector("search"),
                "refine": _Detector("refine"),
                "surface": _Surface(),
            },
        )
        self.assertIsNone(runner.map_bridge)
        self.assertIsNone(runner.obstacle_projector)
        cycle = runner.process(
            "frame.jpg", image_width=640, image_height=640,
            frame_seq=0, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(cycle["roles"], ["obstacle", "search"])
        self.assertFalse(cycle["motion_authorized"])

    def test_wrong_role_task_and_incomplete_backends_fail_closed(self) -> None:
        plan = _plan()
        plan["models"][3]["task"] = "yolo_detection"
        with self.assertRaisesRegex(ValueError, "surface"):
            build_runner_from_verified_plan(plan, {})
        with self.assertRaisesRegex(ValueError, "exactly match"):
            build_runner_from_verified_plan(_plan(), {"search": _Detector("search")})

    def test_optional_fifth_leaf_head_produces_polygon_event_without_motion(self) -> None:
        runner = build_runner_from_verified_plan(
            _five_role_plan(),
            {
                "obstacle": _Detector("obstacle"),
                "search": _Detector("search"),
                "refine": _Detector("refine"),
                "leaf": _Leaf(),
                "surface": _Surface(),
            },
        )
        cycle = runner.process(
            "frame.jpg", image_width=640, image_height=640,
            frame_seq=0, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(cycle["roles"], ["obstacle", "leaf", "surface"])
        self.assertEqual(len(cycle["events"]["leaf"]["detections"]), 1)
        self.assertEqual(cycle["events"]["leaf"]["detections"][0]["track_id"], "track-1000001")
        self.assertEqual(
            cycle["events"]["leaf"]["detections"][0]["class_name"],
            "fallen_leaf_patch",
        )
        self.assertFalse(cycle["motion_authorized"])
        self.assertEqual(cycle["leaf_surface_gate"]["accepted"], 1)
        self.assertEqual(cycle["leaf_surface_gate"]["samples_per_polygon"], 321)
        self.assertEqual(cycle["leaf_surface_gate"]["minimum_traversable_probability"], 0.82)
        self.assertEqual(runner.config.leaf_surface_context_ring_fraction, 0.12)
        self.assertEqual(runner.config.leaf_surface_context_ring_min_px, 7)
        self.assertEqual(runner.config.leaf_surface_context_ring_max_px, 42)

    def test_fifth_role_uses_one_atomic_map_transaction(self) -> None:
        runner = build_runner_from_verified_plan(
            _five_role_plan(),
            {
                "obstacle": _Detector("obstacle"),
                "search": _Detector("search"),
                "refine": _Detector("refine"),
                "leaf": _Leaf(),
                "surface": _Surface(),
            },
        )
        runner.map_bridge = VisionMapBridge(
            SemanticOccupancyGrid(GridConfig(
                width_m=8.0, height_m=6.0, resolution_m=0.1,
                origin_x_m=0.0, origin_y_m=-3.0,
            )),
            MappingPolicy(
                candidate_litter_classes=frozenset({"litter", "fallen_leaf_patch"}),
                static_obstacle_classes=frozenset({"static_obstacle"}),
                dynamic_obstacle_classes=frozenset({"dynamic_obstacle"}),
            ),
        )
        cycle = runner.process(
            "frame.jpg", image_width=640, image_height=640,
            frame_seq=0, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(cycle["map"]["schema"], "cleaner.vision-multimodel-map-ingest/1.0")
        self.assertEqual(cycle["map"]["model_lineage"].keys(), {"leaf", "obstacle"})
        self.assertEqual(cycle["map"]["ignored"], {"position_invalid": 1})
        self.assertFalse(cycle["map"]["motion_authorized"])

    def test_nontraversable_leaf_remains_annotated_but_never_enters_map(self) -> None:
        runner = build_runner_from_verified_plan(
            _five_role_plan(),
            {
                "obstacle": _Detector("obstacle"),
                "search": _Detector("search"),
                "refine": _Detector("refine"),
                "leaf": _Leaf(),
                "surface": _Surface(0.1),
            },
        )
        runner.map_bridge = VisionMapBridge(
            SemanticOccupancyGrid(GridConfig(
                width_m=8.0, height_m=6.0, resolution_m=0.1,
                origin_x_m=0.0, origin_y_m=-3.0,
            )),
            MappingPolicy(
                candidate_litter_classes=frozenset({"litter", "fallen_leaf_patch"}),
                static_obstacle_classes=frozenset({"static_obstacle"}),
                dynamic_obstacle_classes=frozenset({"dynamic_obstacle"}),
            ),
        )
        cycle = runner.process(
            "frame.jpg", image_width=640, image_height=640,
            frame_seq=0, capture_monotonic_ns=time.monotonic_ns(),
        )
        self.assertEqual(len(cycle["events"]["leaf"]["detections"]), 1)
        self.assertEqual(cycle["leaf_surface_gate"]["accepted"], 0)
        self.assertEqual(cycle["leaf_surface_gate"]["rejected"], 1)
        self.assertEqual(cycle["map"]["accepted"]["candidate_litter"], 0)
        self.assertFalse(cycle["motion_authorized"])

    def test_replay_writes_bounded_offline_claims_and_never_authorizes_motion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.jpg"
            Image.new("RGB", (32, 24), "gray").save(image)
            output = root / "cycles.jsonl"
            runner = _CycleRunner()
            report = run_multimodel_replay(
                runner, [image], output, input_fps=1000.0, maximum_frames=2
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(report["frames"], 2)
            self.assertEqual(report["model_jobs"], 4)
            self.assertFalse(report["live_camera_validated"])
            self.assertFalse(report["map_localization_validated"])
            self.assertFalse(report["board_concurrency_validated"])
            self.assertFalse(report["motion_authorized"])

    def test_replay_rejects_any_motion_authorization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.jpg"
            Image.new("RGB", (4, 4), "black").save(image)
            with self.assertRaisesRegex(RuntimeError, "no-motion"):
                run_multimodel_replay(
                    _CycleRunner(authorize=True), [image], root / "out.jsonl",
                    input_fps=10.0, maximum_frames=1,
                )

    def test_replay_rejects_nonfinite_rate(self) -> None:
        with self.assertRaisesRegex(ValueError, "input_fps"):
            run_multimodel_replay(
                _CycleRunner(), [Path("frame.jpg")], "out.jsonl",
                input_fps=float("nan"), maximum_frames=1,
            )

    def test_replay_binds_every_speed_sample_to_its_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.jpg"
            Image.new("RGB", (8, 6), "gray").save(image)
            trace_path = root / "speed.jsonl"
            rows = [
                {
                    "schema": SPEED_TRACE_SAMPLE_SCHEMA,
                    "frame_seq": 0,
                    "vehicle_speed_mps": 0.2,
                    "sample_age_ms": 5.0,
                },
                {
                    "schema": SPEED_TRACE_SAMPLE_SCHEMA,
                    "frame_seq": 1,
                    "vehicle_speed_mps": 1.2,
                    "sample_age_ms": 151.0,
                },
            ]
            trace_path.write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            runner = _CycleRunner()
            report = run_multimodel_replay(
                runner,
                [image],
                root / "cycles.jsonl",
                input_fps=1000.0,
                maximum_frames=0,
                speed_trace=load_replay_speed_trace(trace_path),
            )
            self.assertEqual(len(runner.calls), 2)
            for expected, (_image, kwargs) in zip(rows, runner.calls):
                self.assertEqual(kwargs["vehicle_speed_mps"], expected["vehicle_speed_mps"])
                age_ns = (
                    kwargs["capture_monotonic_ns"]
                    - kwargs["speed_sample_monotonic_ns"]
                )
                self.assertEqual(age_ns, round(expected["sample_age_ms"] * 1_000_000))
            self.assertEqual(report["speed_samples_consumed"], 2)
            self.assertEqual(
                report["speed_evidence"]["mode"], "frame_aligned_offline_replay_only"
            )
            self.assertFalse(report["live_odometry_validated"])
            self.assertFalse(report["motion_authorized"])

    def test_replay_refuses_more_frames_than_speed_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "frame.jpg"
            Image.new("RGB", (8, 6), "gray").save(image)
            trace_path = root / "speed.jsonl"
            trace_path.write_text(
                json.dumps({
                    "schema": SPEED_TRACE_SAMPLE_SCHEMA,
                    "frame_seq": 0,
                    "vehicle_speed_mps": 0.2,
                    "sample_age_ms": 0.0,
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "exceed"):
                run_multimodel_replay(
                    _CycleRunner(),
                    [image],
                    root / "cycles.jsonl",
                    input_fps=10.0,
                    maximum_frames=2,
                    speed_trace=load_replay_speed_trace(trace_path),
                )


if __name__ == "__main__":
    unittest.main()
