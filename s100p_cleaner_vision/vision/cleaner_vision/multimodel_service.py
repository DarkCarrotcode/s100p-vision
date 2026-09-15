from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import time
from typing import Any, Callable, Mapping

from PIL import Image

from .board_benchmark import (
    build_hbm_backends,
    load_benchmark_plan,
    validated_leaf_surface_gate,
)
from .backends.binary_semantic_candidate_backend import BinarySemanticCandidateBackend
from .compute_scheduler import AdaptiveComputeScheduler, ComputeSchedulerConfig
from .multimodel_runtime import MultiModelCycleRunner, MultiModelRuntimeConfig
from .pipeline import VisionPipeline
from .replay import iter_images
from .speed_trace import ReplaySpeedTrace, load_replay_speed_trace
from .tracker import IouTracker


REPORT_SCHEMA = "cleaner.vision-multimodel-replay-report/1.0"
REQUIRED_ROLES = ("obstacle", "search", "refine", "surface")
ROLE_ORDER = ("obstacle", "search", "refine", "leaf", "surface")


class _Stop:
    requested = False

    def __call__(self, _signum: int, _frame: Any) -> None:
        self.requested = True


def _rows_by_role(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    models = plan.get("models")
    if not isinstance(models, list):
        raise ValueError("multimodel plan models must be an array")
    rows: dict[str, Mapping[str, Any]] = {}
    for row in models:
        if not isinstance(row, Mapping):
            raise ValueError("multimodel plan rows must be objects")
        role = row.get("role")
        if role not in ROLE_ORDER or role in rows:
            raise ValueError("multimodel plan roles must be unique and recognized")
        rows[str(role)] = row
    if not set(REQUIRED_ROLES).issubset(rows) or len(rows) not in {4, 5}:
        raise ValueError("multimodel plan must contain four required roles and optional leaf")
    for role in ("obstacle", "search", "refine"):
        if rows[role].get("task") not in {"yolo_detection", "yolo_segmentation"}:
            raise ValueError(f"{role} must use a YOLO detection or segmentation task")
    if rows["surface"].get("task") != "semantic_binary":
        raise ValueError("surface must use the semantic_binary task")
    if "leaf" in rows and rows["leaf"].get("task") != "semantic_binary":
        raise ValueError("leaf must use the semantic_binary task")
    return rows


def build_runner_from_verified_plan(
    plan: Mapping[str, Any],
    backends: Mapping[str, Any],
    *,
    source: str = "offline_replay_front",
    frame_id: str = "camera_front_optical_frame",
) -> MultiModelCycleRunner:
    """Build the four-role runner after HBM files and hashes were verified.

    This Phase-A constructor intentionally omits the map bridge and calibrated
    obstacle projector.  Every detection therefore carries an invalid map
    position until target-camera calibration and synchronized poses exist.
    """
    rows = _rows_by_role(plan)
    if set(backends) != set(rows):
        raise ValueError("multimodel service backends must exactly match plan roles")
    tables = {}
    for role in rows:
        backend_table = getattr(backends[role], "class_table", None)
        tables[role] = (
            {int(index): str(name) for index, name in backend_table.items()}
            if isinstance(backend_table, Mapping)
            else {index: str(name) for index, name in enumerate(rows[role]["class_names"])}
        )
    pipelines = {
        role: VisionPipeline(
            backends[role],
            source=source,
            frame_id=frame_id,
            tracker=IouTracker(starting_id={
                "search": 1,
                "obstacle": 2_000_001,
                "refine": 3_000_001,
            }[role]),
            allowed_classes=tables[role],
        )
        for role in ("obstacle", "search", "refine")
    }
    leaf_pipeline = None
    scheduler = None
    runtime_config = MultiModelRuntimeConfig()
    if "leaf" in rows:
        gate = validated_leaf_surface_gate(plan)
        assert gate is not None
        runtime_config = MultiModelRuntimeConfig(
            leaf_surface_samples=int(gate["sample_count"]),
            leaf_surface_context_ring_fraction=float(gate["context_ring_fraction"]),
            leaf_surface_context_ring_min_px=int(gate["context_ring_min_px"]),
            leaf_surface_context_ring_max_px=int(gate["context_ring_max_px"]),
            minimum_leaf_traversable_probability=float(
                gate["minimum_traversable_probability"]
            ),
            minimum_leaf_valid_contact_fraction=float(
                gate["minimum_valid_contact_fraction"]
            ),
        )
        leaf_backend = BinarySemanticCandidateBackend(
            backends["leaf"],
            class_id=1,
            class_name=str(rows["leaf"]["class_names"][1]),
            confidence=float(rows["leaf"]["confidence"]),
            minimum_component_area_px=int(rows["leaf"].get("minimum_component_area_px", 400)),
        )
        leaf_pipeline = VisionPipeline(
            leaf_backend,
            source=source,
            frame_id=frame_id,
            tracker=IouTracker(starting_id=1_000_001),
            allowed_classes={1: str(rows["leaf"]["class_names"][1])},
        )
        scheduler = AdaptiveComputeScheduler(ComputeSchedulerConfig(
            nominal_fps=(15.0, 10.0, 5.0, 5.0, 5.0),
            degraded_fps=(15.0, 7.5, 2.0, 2.0, 2.0),
            critical_fps=(15.0, 5.0, 0.0, 0.0, 0.0),
        ))
    return MultiModelCycleRunner(
        search_pipeline=pipelines["search"],
        obstacle_pipeline=pipelines["obstacle"],
        refine_pipeline=pipelines["refine"],
        leaf_pipeline=leaf_pipeline,
        surface_backend=backends["surface"],
        search_classes=tables["search"],
        obstacle_classes=tables["obstacle"],
        refine_classes=tables["refine"],
        leaf_classes=({1: str(rows["leaf"]["class_names"][1])} if "leaf" in rows else None),
        scheduler=scheduler,
        static_classes=frozenset({"static_obstacle"}) & frozenset(tables["obstacle"].values()),
        dynamic_classes=(
            frozenset({"dynamic_obstacle", "person", "vehicle", "animal"})
            & frozenset(tables["obstacle"].values())
        ),
        config=runtime_config,
    )


def run_multimodel_replay(
    runner: Any,
    images: list[Path],
    output: str | Path,
    *,
    input_fps: float,
    maximum_frames: int = 0,
    speed_trace: ReplaySpeedTrace | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    if not images:
        raise ValueError("multimodel replay requires at least one image")
    if not isinstance(maximum_frames, int) or isinstance(maximum_frames, bool) or maximum_frames < 0:
        raise ValueError("maximum_frames must be a nonnegative integer")
    if (
        not isinstance(input_fps, (int, float))
        or isinstance(input_fps, bool)
        or not math.isfinite(float(input_fps))
        or input_fps <= 0
    ):
        raise ValueError("input_fps must be positive")
    if speed_trace is not None:
        if maximum_frames == 0:
            maximum_frames = len(speed_trace)
        elif maximum_frames > len(speed_trace):
            raise ValueError("requested replay frames exceed the aligned speed trace")
    output_path = Path(output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    period_s = 1.0 / float(input_fps)
    started_s = time.monotonic()
    started_ns = time.monotonic_ns()
    frames = stale = model_jobs = 0
    speed_stale_cycles = speed_policy_observed_cycles = 0
    obstacle_spatial_sampling_violations = 0
    role_dispatches = {role: 0 for role in ROLE_ORDER}
    last_capture_ns = -1
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        while not should_stop() and (maximum_frames == 0 or frames < maximum_frames):
            deadline_s = started_s + frames * period_s
            delay_s = deadline_s - time.monotonic()
            if delay_s > 0:
                time.sleep(delay_s)
            capture_ns = max(time.monotonic_ns(), last_capture_ns + 1)
            last_capture_ns = capture_ns
            image_path = images[frames % len(images)]
            with Image.open(image_path) as image:
                width, height = image.size
            speed_kwargs: dict[str, Any] = {}
            if speed_trace is not None:
                speed, speed_sample_ns = speed_trace.bind_frame(frames, capture_ns)
                speed_kwargs = {
                    "vehicle_speed_mps": speed,
                    "speed_sample_monotonic_ns": speed_sample_ns,
                }
            cycle = runner.process(
                str(image_path),
                image_width=width,
                image_height=height,
                frame_seq=frames,
                capture_monotonic_ns=capture_ns,
                **speed_kwargs,
            )
            if cycle.get("motion_authorized") is not False:
                raise RuntimeError("multimodel cycle violated the no-motion contract")
            roles = cycle.get("roles")
            if (
                not isinstance(roles, list)
                or len(roles) != len(set(roles))
                or any(role not in ROLE_ORDER for role in roles)
            ):
                raise RuntimeError("multimodel cycle returned invalid role accounting")
            for role in roles:
                role_dispatches[role] += 1
            model_jobs += len(roles)
            stale += int(cycle.get("stale_frame_dropped") is True)
            speed_policy = cycle.get("speed_policy")
            if isinstance(speed_policy, Mapping):
                speed_policy_observed_cycles += 1
                speed_stale_cycles += int(speed_policy.get("speed_sample_stale") is True)
                obstacle_spatial_sampling_violations += int(
                    speed_policy.get("obstacle_spatial_sampling_met") is False
                )
            stream.write(json.dumps(cycle, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            frames += 1
    elapsed_s = max(1e-9, (time.monotonic_ns() - started_ns) / 1_000_000_000.0)
    return {
        "schema": REPORT_SCHEMA,
        "input_mode": "offline_image_replay",
        "output": str(output_path),
        "frames": frames,
        "model_jobs": model_jobs,
        "role_dispatches": role_dispatches,
        "stale_frames": stale,
        "elapsed_s": elapsed_s,
        "effective_input_fps": frames / elapsed_s,
        "speed_evidence": (
            speed_trace.report()
            if speed_trace is not None
            else {
                "mode": "not_supplied",
                "live_odometry_validated": False,
                "motion_authorized": False,
            }
        ),
        "speed_samples_consumed": frames if speed_trace is not None else 0,
        "speed_policy_observed_cycles": speed_policy_observed_cycles,
        "speed_stale_cycles": speed_stale_cycles,
        "obstacle_spatial_sampling_violations": obstacle_spatial_sampling_violations,
        "live_camera_validated": False,
        "live_odometry_validated": False,
        "map_localization_validated": False,
        "board_concurrency_validated": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Independent four-role or optional five-role S100P HBM offline replay process"
    )
    parser.add_argument("--plan", required=True, help="hash-bound four-role HBM plan")
    parser.add_argument("--input", required=True, help="image or image directory")
    parser.add_argument("--output", required=True, help="JSONL cycle output")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--frames", type=int, default=0, help="0 means run until signalled")
    parser.add_argument(
        "--speed-trace",
        help=(
            "frame-aligned cleaner.vision-speed-trace-sample/1.0 JSONL; "
            "offline replay only, not live odometry"
        ),
    )
    args = parser.parse_args()
    plan = load_benchmark_plan(args.plan)
    images = iter_images(Path(args.input).resolve())
    if not images:
        raise RuntimeError("multimodel replay input contains no supported images")
    backends = build_hbm_backends(plan)
    runner = build_runner_from_verified_plan(plan, backends)
    speed_trace = (
        load_replay_speed_trace(args.speed_trace)
        if args.speed_trace is not None
        else None
    )
    stop = _Stop()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    report = run_multimodel_replay(
        runner,
        images,
        args.output,
        input_fps=args.fps,
        maximum_frames=args.frames,
        speed_trace=speed_trace,
        should_stop=lambda: stop.requested,
    )
    report["plan_path"] = plan["_plan_path"]
    print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
