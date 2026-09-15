import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.board_benchmark import (
    find_processes,
    load_benchmark_plan,
    run_mixed_benchmark,
    sample_board_resources,
)


class _Backend:
    def __init__(self, total: float, split: bool = True) -> None:
        self.total = total
        self.split = split

    def predict(self, _image):
        timing = {"total": self.total}
        if self.split:
            timing.update(preprocess=1.0, inference=2.0, postprocess=3.0)
        return [], timing


def _leaf_surface_gate() -> dict:
    return {
        "schema": "cleaner.vision-leaf-surface-gate/1.0",
        "sampling_method": "outside_polygon_context_ring",
        "support_semantics": "sweepable_hardscape_context",
        "sample_count": 257,
        "context_ring_fraction": 0.1,
        "context_ring_min_px": 6,
        "context_ring_max_px": 48,
        "minimum_traversable_probability": 0.8,
        "minimum_valid_contact_fraction": 0.8,
    }


class BoardBenchmarkTests(unittest.TestCase):
    def test_plan_accepts_hash_bound_coco_dynamic_auxiliary_only_for_obstacle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for role in ("obstacle", "search", "refine", "surface"):
                artifact = root / f"{role}.hbm"
                artifact.write_bytes(role.encode())
                models.append({
                    "role": role,
                    "task": "semantic_binary" if role == "surface" else (
                        "yolo_segmentation" if role == "obstacle" else "yolo_detection"
                    ),
                    "model_path": str(artifact),
                    "sha256": hashlib.sha256(role.encode()).hexdigest(),
                    "class_names": (
                        ["background", "foreground"] if role == "surface" else
                        (["static_obstacle", "dynamic_obstacle"] if role == "obstacle" else ["foreground"])
                    ),
                    "confidence": 0.25,
                })
            auxiliary = root / "coco.hbm"
            auxiliary.write_bytes(b"coco")
            models[0]["auxiliary_dynamic"] = {
                "task": "yolo_detection",
                "model_path": str(auxiliary),
                "sha256": hashlib.sha256(b"coco").hexdigest(),
                "class_preset": "coco80_internal",
                "confidence": 0.05,
                "nms_iou": 0.60,
                "duplicate_iou": 0.50,
            }
            plan = root / "fusion.json"
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0", "models": models,
            }), encoding="utf-8")
            loaded = load_benchmark_plan(plan)
            self.assertEqual(
                loaded["models"][0]["auxiliary_dynamic"]["class_preset"],
                "coco80_internal",
            )
            models[1]["auxiliary_dynamic"] = models[0].pop("auxiliary_dynamic")
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0", "models": models,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only on"):
                load_benchmark_plan(plan)

    def test_plan_requires_existing_hash_matched_hbm_for_every_role(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for role in ("obstacle", "search", "refine", "surface"):
                artifact = root / f"{role}.hbm"
                artifact.write_bytes(role.encode())
                models.append({
                    "role": role,
                    "task": "semantic_binary" if role == "surface" else "yolo_detection",
                    "model_path": str(artifact),
                    "sha256": hashlib.sha256(role.encode()).hexdigest(),
                    "class_names": (
                        ["background", "foreground"]
                        if role == "surface" else ["foreground"]
                    ),
                    "confidence": 0.25,
                })
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0",
                "models": models,
            }), encoding="utf-8")
            loaded = load_benchmark_plan(plan)
            self.assertEqual(len(loaded["models"]), 4)
            models[0]["sha256"] = "0" * 64
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0",
                "models": models,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_benchmark_plan(plan)

    def test_semantic_binary_plan_requires_exactly_two_unique_classes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for role in ("obstacle", "search", "refine", "surface"):
                artifact = root / f"{role}.hbm"
                artifact.write_bytes(role.encode())
                models.append({
                    "role": role,
                    "task": "semantic_binary" if role == "surface" else "yolo_detection",
                    "model_path": str(artifact),
                    "sha256": hashlib.sha256(role.encode()).hexdigest(),
                    "class_names": ["foreground"],
                    "confidence": 0.25,
                })
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0",
                "models": models,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly two"):
                load_benchmark_plan(plan)

    def test_plan_accepts_optional_hash_bound_leaf_semantic_role(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for role in ("obstacle", "search", "refine", "leaf", "surface"):
                artifact = root / f"{role}.hbm"
                artifact.write_bytes(role.encode())
                semantic = role in {"leaf", "surface"}
                models.append({
                    "role": role,
                    "task": "semantic_binary" if semantic else "yolo_detection",
                    "model_path": str(artifact),
                    "sha256": hashlib.sha256(role.encode()).hexdigest(),
                    "class_names": ["background", "foreground"] if semantic else ["foreground"],
                    "confidence": 0.25,
                })
            plan = root / "five.json"
            plan.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0",
                "models": models,
                "leaf_surface_gate": _leaf_surface_gate(),
            }), encoding="utf-8")
            loaded = load_benchmark_plan(plan)
            self.assertEqual({row["role"] for row in loaded["models"]}, {
                "obstacle", "search", "refine", "leaf", "surface"
            })

            missing_gate = root / "five_missing_gate.json"
            missing_gate.write_text(json.dumps({
                "schema": "cleaner.vision-board-benchmark-plan/1.0",
                "models": models,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicit leaf_surface_gate"):
                load_benchmark_plan(missing_gate)

            payload = json.loads(plan.read_text(encoding="utf-8"))
            payload["leaf_surface_gate"]["sampling_method"] = "inside_leaf_polygon"
            plan.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside-polygon"):
                load_benchmark_plan(plan)

    def test_mixed_report_never_authorizes_motion_or_updates_qualification(self) -> None:
        backends = {
            "obstacle": _Backend(6.0),
            "search": _Backend(5.0),
            "refine": _Backend(4.0),
            "surface": _Backend(3.0, split=False),
        }
        resources = {"capture_monotonic_ns": 1}
        report = run_mixed_benchmark(
            backends,
            [Path("frame.jpg")],
            iterations=3,
            frame_fps=1000.0,
            require_processes=("qwen", "sensevoice"),
            resource_sampler=lambda: resources,
            process_finder=lambda patterns: {item: [10] for item in patterns},
            sleep=lambda _seconds: None,
        )
        self.assertEqual(report["status"], "completed")
        self.assertFalse(report["motion_authorized"])
        self.assertFalse(report["qualification_updated"])
        self.assertTrue(report["required_processes_present_in_every_sample"])
        self.assertIsNone(report["role_timing"]["surface"]["inference"]["p95_ms"])
        self.assertEqual(report["role_timing"]["surface"]["inference"]["count"], 0)

    def test_high_speed_benchmark_measures_safety_first_scheduler_policy(self) -> None:
        backends = {
            "obstacle": _Backend(6.0),
            "search": _Backend(5.0),
            "refine": _Backend(4.0),
            "surface": _Backend(3.0, split=False),
        }
        report = run_mixed_benchmark(
            backends,
            [Path("frame.jpg")],
            iterations=3,
            frame_fps=1000.0,
            vehicle_speed_mps=2.0,
            resource_sampler=lambda: {"capture_monotonic_ns": 1},
            process_finder=lambda _patterns: {},
            sleep=lambda _seconds: None,
        )
        self.assertEqual(report["vehicle_speed_mps_requested"], 2.0)
        self.assertEqual(report["scheduler"]["active_rates_fps"]["obstacle"], 20.0)
        self.assertGreaterEqual(
            report["scheduler"]["statistics"]["speed_suppressed_cycles"], 1
        )
        self.assertEqual(report["role_timing"]["refine"]["total"]["count"], 0)
        self.assertEqual(report["role_timing"]["surface"]["total"]["count"], 0)
        self.assertFalse(report["motion_authorized"])

    def test_resource_sampler_reads_fixture_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "proc").mkdir()
            (root / "proc/loadavg").write_text("1.0 2.0 3.0 1/2 3\n", encoding="utf-8")
            (root / "proc/meminfo").write_text(
                "MemTotal: 1000 kB\nMemAvailable: 400 kB\nCmaFree: 20 kB\n",
                encoding="utf-8",
            )
            zone = root / "sys/class/thermal/thermal_zone0"
            zone.mkdir(parents=True)
            (zone / "temp").write_text("42500\n", encoding="utf-8")
            (zone / "type").write_text("soc\n", encoding="utf-8")
            sample = sample_board_resources(root)
            self.assertEqual(sample["loadavg"], [1.0, 2.0, 3.0])
            self.assertEqual(sample["memory_kib"]["MemAvailable"], 400)
            self.assertEqual(sample["thermal_c"]["thermal_zone0:soc"], 42.5)

    def test_process_finder_reads_literal_cmdlines_from_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pid, command in ((101, b"/opt/qwen-server\0--model\0small"), (102, b"other")):
                process = root / "proc" / str(pid)
                process.mkdir(parents=True)
                (process / "cmdline").write_bytes(command)
            self.assertEqual(
                find_processes(("qwen-server", "sensevoice"), root),
                {"qwen-server": [101], "sensevoice": []},
            )


if __name__ == "__main__":
    unittest.main()
