from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Iterable, Mapping

from .backends.s100p_hbm_backend import S100PHbmBackend
from .backends.s100p_binary_semantic_backend import S100PBinarySemanticBackend
from .coco_obstacles import (
    COCO80_INTERNAL_NAMES, COCO_DYNAMIC_INTERNAL_NAMES, COCODynamicObstacleBackend,
)
from .compute_scheduler import AdaptiveComputeScheduler, ComputeSchedulerConfig, ScheduledFrame
from .flat_ground_obstacles import FlatGroundObstacleFusionBackend
from .replay import iter_images


PLAN_SCHEMA = "cleaner.vision-board-benchmark-plan/1.0"
REPORT_SCHEMA = "cleaner.vision-board-benchmark-report/1.0"
REQUIRED_ROLES = ("obstacle", "search", "refine", "surface")
ROLE_ORDER = ("obstacle", "search", "refine", "leaf", "surface")
LEAF_SURFACE_GATE_SCHEMA = "cleaner.vision-leaf-surface-gate/1.0"
LEAF_SURFACE_SAMPLING_METHOD = "outside_polygon_context_ring"
AUXILIARY_DYNAMIC_FIELDS = {
    "task", "model_path", "sha256", "class_preset", "confidence", "nms_iou",
    "duplicate_iou",
}


def validated_leaf_surface_gate(plan: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the safety-critical leaf-to-map surface gate in a plan.

    Four-role plans do not use this gate.  A five-role plan must bind every
    parameter explicitly so a code-default change cannot silently alter map
    admission semantics after the HBM plan has been reviewed.
    """
    models = plan.get("models")
    has_leaf = isinstance(models, list) and any(
        isinstance(row, Mapping) and row.get("role") == "leaf" for row in models
    )
    raw = plan.get("leaf_surface_gate")
    if not has_leaf:
        if raw is not None:
            raise ValueError("leaf_surface_gate is forbidden without a leaf role")
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("five-role plan requires an explicit leaf_surface_gate")
    required = {
        "schema",
        "sampling_method",
        "support_semantics",
        "sample_count",
        "context_ring_fraction",
        "context_ring_min_px",
        "context_ring_max_px",
        "minimum_traversable_probability",
        "minimum_valid_contact_fraction",
    }
    if set(raw) != required:
        raise ValueError("leaf_surface_gate fields must exactly match the versioned contract")
    if raw.get("schema") != LEAF_SURFACE_GATE_SCHEMA:
        raise ValueError(f"leaf_surface_gate schema must be {LEAF_SURFACE_GATE_SCHEMA}")
    if raw.get("sampling_method") != LEAF_SURFACE_SAMPLING_METHOD:
        raise ValueError("leaf surface gate must use outside-polygon context-ring sampling")
    if raw.get("support_semantics") != "sweepable_hardscape_context":
        raise ValueError("leaf surface gate support semantics must be sweepable hardscape context")
    sample_count = raw.get("sample_count")
    minimum_px = raw.get("context_ring_min_px")
    maximum_px = raw.get("context_ring_max_px")
    if (
        not isinstance(sample_count, int)
        or isinstance(sample_count, bool)
        or not 16 <= sample_count <= 4096
    ):
        raise ValueError("leaf_surface_gate sample_count must be an integer in [16, 4096]")
    if (
        not isinstance(minimum_px, int)
        or isinstance(minimum_px, bool)
        or minimum_px < 1
        or not isinstance(maximum_px, int)
        or isinstance(maximum_px, bool)
        or maximum_px < minimum_px
    ):
        raise ValueError("leaf_surface_gate context ring pixel bounds are invalid")
    fraction = raw.get("context_ring_fraction")
    if (
        not isinstance(fraction, (int, float))
        or isinstance(fraction, bool)
        or not math.isfinite(float(fraction))
        or not 0.01 <= float(fraction) <= 0.50
    ):
        raise ValueError("leaf_surface_gate context_ring_fraction must be in [0.01, 0.50]")
    for field in (
        "minimum_traversable_probability",
        "minimum_valid_contact_fraction",
    ):
        value = raw.get(field)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"leaf_surface_gate {field} must be in [0, 1]")
    return dict(raw)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return float(ordered[index])


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean_ms": float(statistics.fmean(values)) if values else None,
        "p50_ms": _percentile(values, 0.50),
        "p95_ms": _percentile(values, 0.95),
        "p99_ms": _percentile(values, 0.99),
        "max_ms": max(values) if values else None,
    }


def _validate_auxiliary_dynamic(row: Mapping[str, Any]) -> None:
    auxiliary = row.get("auxiliary_dynamic")
    if auxiliary is None:
        return
    if row.get("role") != "obstacle" or row.get("task") != "yolo_segmentation":
        raise ValueError("auxiliary_dynamic is allowed only on the segmented obstacle role")
    if not isinstance(auxiliary, Mapping) or set(auxiliary) != AUXILIARY_DYNAMIC_FIELDS:
        raise ValueError("auxiliary_dynamic fields must exactly match the versioned contract")
    if auxiliary.get("task") != "yolo_detection":
        raise ValueError("auxiliary_dynamic must use yolo_detection")
    if auxiliary.get("class_preset") != "coco80_internal":
        raise ValueError("auxiliary_dynamic must bind the coco80_internal channel order")
    path = Path(str(auxiliary.get("model_path", "")))
    if path.suffix.lower() != ".hbm" or not path.is_file():
        raise FileNotFoundError(f"verified auxiliary dynamic HBM is missing: {path}")
    expected = str(auxiliary.get("sha256", "")).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("invalid SHA-256 for auxiliary_dynamic")
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"HBM SHA-256 mismatch for auxiliary_dynamic: {actual}")
    for field in ("confidence", "nms_iou", "duplicate_iou"):
        value = auxiliary.get(field)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not 0.0 < float(value) < 1.0
        ):
            raise ValueError(f"{field} is invalid for auxiliary_dynamic")


def load_benchmark_plan(path: str | Path) -> dict[str, Any]:
    plan_path = Path(path).resolve()
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"benchmark plan schema must be {PLAN_SCHEMA}")
    models = payload.get("models")
    if not isinstance(models, list) or len(models) not in {4, 5}:
        raise ValueError("benchmark plan must contain four required roles and optional leaf")
    found: set[str] = set()
    for row in models:
        if not isinstance(row, dict):
            raise ValueError("benchmark model rows must be objects")
        role = row.get("role")
        if role not in ROLE_ORDER or role in found:
            raise ValueError("benchmark model roles must be unique and recognized")
        found.add(role)
        task = row.get("task")
        if task not in {"yolo_detection", "yolo_segmentation", "semantic_binary"}:
            raise ValueError(f"unsupported benchmark task for {role!r}")
        model_path = Path(str(row.get("model_path", "")))
        if model_path.suffix.lower() != ".hbm" or not model_path.is_file():
            raise FileNotFoundError(f"verified HBM artifact is missing for {role}: {model_path}")
        expected = str(row.get("sha256", "")).lower()
        if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
            raise ValueError(f"invalid SHA-256 for {role}")
        actual = _sha256(model_path)
        if actual != expected:
            raise ValueError(f"HBM SHA-256 mismatch for {role}: {actual}")
        classes = row.get("class_names")
        if not isinstance(classes, list) or not classes or any(
            not isinstance(item, str) or not item.strip() for item in classes
        ):
            raise ValueError(f"class_names are invalid for {role}")
        if len(classes) != len(set(classes)):
            raise ValueError(f"class_names must be unique for {role}")
        if task == "semantic_binary" and len(classes) != 2:
            raise ValueError(f"semantic_binary requires exactly two classes for {role}")
        confidence = row.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 < confidence < 1:
            raise ValueError(f"confidence is invalid for {role}")
        pad_value = row.get("letterbox_pad_value", 114)
        if not isinstance(pad_value, int) or isinstance(pad_value, bool) or not 0 <= pad_value <= 255:
            raise ValueError(f"letterbox_pad_value is invalid for {role}")
        _validate_auxiliary_dynamic(row)
    if not set(REQUIRED_ROLES).issubset(found) or found - set(ROLE_ORDER):
        raise ValueError("benchmark plan is missing a required role or contains an unknown role")
    validated_leaf_surface_gate(payload)
    payload["_plan_path"] = str(plan_path)
    return payload


def build_hbm_backends(plan: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for row in plan["models"]:
        role = row["role"]
        if row["task"] == "semantic_binary":
            result[role] = S100PBinarySemanticBackend(
                row["model_path"],
                class_names=tuple(row["class_names"]),
                confidence=float(row["confidence"]),
            )
        else:
            auxiliary = row.get("auxiliary_dynamic")
            primary = S100PHbmBackend(
                row["model_path"],
                class_names=row["class_names"],
                confidence=float(row["confidence"]),
                nms_iou=float(row.get("nms_iou", 0.55)),
                segmentation=row["task"] == "yolo_segmentation",
                letterbox_pad_value=int(row.get("letterbox_pad_value", 114)),
                included_class_names=(
                    ("static_obstacle",) if auxiliary is not None else row["class_names"]
                ),
                max_detections=int(row.get("max_detections", 300)),
            )
            if auxiliary is None:
                result[role] = primary
            else:
                raw_auxiliary = S100PHbmBackend(
                    auxiliary["model_path"],
                    class_names=COCO80_INTERNAL_NAMES,
                    confidence=float(auxiliary["confidence"]),
                    nms_iou=float(auxiliary["nms_iou"]),
                    segmentation=False,
                    letterbox_pad_value=int(row.get("letterbox_pad_value", 114)),
                    included_class_names=COCO_DYNAMIC_INTERNAL_NAMES,
                    max_detections=int(auxiliary.get("max_detections", 300)),
                )
                result[role] = FlatGroundObstacleFusionBackend(
                    primary,
                    COCODynamicObstacleBackend(raw_auxiliary),
                    duplicate_iou=float(auxiliary["duplicate_iou"]),
                )
    return result


def _read_number(path: Path, divisor: float = 1.0) -> float | None:
    try:
        value = float(path.read_text(encoding="utf-8").strip()) / divisor
        return value if math.isfinite(value) else None
    except (OSError, ValueError):
        return None


def sample_board_resources(root: str | Path = "/") -> dict[str, Any]:
    """Read resource counters without changing services, clocks or governors."""

    root_path = Path(root)
    snapshot: dict[str, Any] = {
        "capture_monotonic_ns": time.monotonic_ns(),
        "loadavg": None,
        "memory_kib": {},
        "thermal_c": {},
        "power_w": {},
    }
    try:
        fields = (root_path / "proc/loadavg").read_text(encoding="utf-8").split()
        snapshot["loadavg"] = [float(item) for item in fields[:3]]
    except (OSError, ValueError):
        pass
    try:
        for line in (root_path / "proc/meminfo").read_text(encoding="utf-8").splitlines():
            name, raw = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable", "CmaTotal", "CmaFree"}:
                snapshot["memory_kib"][name] = int(raw.strip().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    thermal_root = root_path / "sys/class/thermal"
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        value = _read_number(zone / "temp", 1000.0)
        if value is not None:
            try:
                name = (zone / "type").read_text(encoding="utf-8").strip()
            except OSError:
                name = zone.name
            snapshot["thermal_c"][f"{zone.name}:{name}"] = value
    hwmon_root = root_path / "sys/class/hwmon"
    for sensor in sorted(hwmon_root.glob("hwmon*/power*_input")):
        value = _read_number(sensor, 1_000_000.0)
        if value is not None:
            snapshot["power_w"][str(sensor.relative_to(root_path))] = value
    return snapshot


def find_processes(patterns: Iterable[str], root: str | Path = "/") -> dict[str, list[int]]:
    """Return literal cmdline matches; a match proves presence, not health."""

    normalized = tuple(item for item in (str(value).strip() for value in patterns) if item)
    result = {pattern: [] for pattern in normalized}
    proc = Path(root) / "proc"
    # CLI arguments contain every requested pattern.  Excluding the benchmark
    # and its complete parent chain prevents matching ourselves or a waiting
    # shell whose command line repeats those arguments.
    excluded: set[int] = set()
    if Path(root).resolve() == Path("/").resolve():
        pid = os.getpid()
        while pid > 0 and pid not in excluded:
            excluded.add(pid)
            try:
                stat = (proc / str(pid) / "stat").read_text(encoding="utf-8")
                close = stat.rfind(")")
                pid = int(stat[close + 2 :].split()[1])
            except (OSError, ValueError, IndexError):
                break
    for directory in proc.glob("[0-9]*"):
        if int(directory.name) in excluded:
            continue
        try:
            cmdline = (directory / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except OSError:
            continue
        for pattern in normalized:
            if pattern in cmdline:
                result[pattern].append(int(directory.name))
    return result


def run_mixed_benchmark(
    backends: Mapping[str, Any],
    images: list[Path],
    *,
    iterations: int,
    frame_fps: float = 15.0,
    vehicle_speed_mps: float | None = None,
    require_processes: Iterable[str] = (),
    resource_sampler: Callable[[], dict[str, Any]] = sample_board_resources,
    process_finder: Callable[[Iterable[str]], dict[str, list[int]]] = find_processes,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    roles = tuple(role for role in ROLE_ORDER if role in backends)
    if not set(REQUIRED_ROLES).issubset(backends) or len(backends) not in {4, 5}:
        raise ValueError("mixed benchmark requires four base roles and optional leaf")
    if not images or iterations < 1 or not math.isfinite(frame_fps) or frame_fps <= 0:
        raise ValueError("images, iterations and frame_fps must be valid")
    if (
        vehicle_speed_mps is not None
        and (
            not math.isfinite(vehicle_speed_mps)
            or vehicle_speed_mps < 0.0
            or vehicle_speed_mps > ComputeSchedulerConfig().maximum_supported_speed_mps
        )
    ):
        raise ValueError("vehicle_speed_mps is invalid or unsupported")
    scheduler = AdaptiveComputeScheduler(
        ComputeSchedulerConfig(
            nominal_fps=(15.0, 10.0, 5.0, 5.0 if "leaf" in backends else 0.0, 5.0 if "leaf" in backends else 2.5),
            degraded_fps=(15.0, 7.5, 2.0, 2.0 if "leaf" in backends else 0.0, 2.0 if "leaf" in backends else 1.0),
            critical_fps=(15.0, 5.0, 0.0, 0.0, 0.0),
        )
    )
    timings: dict[str, dict[str, list[float]]] = {
        role: defaultdict(list) for role in roles
    }
    cycles: list[float] = []
    resources = [resource_sampler()]
    required = tuple(require_processes)
    process_samples = [process_finder(required)]
    period = 1.0 / frame_fps
    started = time.monotonic()
    failures: list[dict[str, Any]] = []
    last_capture_ns = -1
    for sequence in range(iterations):
        target = started + sequence * period
        delay = target - time.monotonic()
        if delay > 0:
            sleep(delay)
        capture_ns = max(time.monotonic_ns(), last_capture_ns + 1)
        last_capture_ns = capture_ns
        image = images[sequence % len(images)]
        scheduler.submit(ScheduledFrame(
            sequence,
            capture_ns,
            image,
            vehicle_speed_mps=vehicle_speed_mps,
            speed_sample_monotonic_ns=(capture_ns if vehicle_speed_mps is not None else None),
        ))
        decision = scheduler.schedule(
            max(time.monotonic_ns(), capture_ns), candidate_present=True
        )
        cycle_started = time.perf_counter_ns()
        success = True
        for role in decision.roles:
            try:
                _, record = backends[role].predict(image)
                if not isinstance(record, dict) or "total" not in record:
                    raise ValueError("backend timing must include total")
                for stage in ("preprocess", "inference", "postprocess", "total"):
                    if stage in record:
                        value = float(record[stage])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError("backend timing must be finite and nonnegative")
                        timings[role][stage].append(value)
            except Exception as error:  # report and fail closed after this cycle
                success = False
                failures.append({"iteration": sequence, "role": role, "error": str(error)})
        elapsed_ms = (time.perf_counter_ns() - cycle_started) / 1_000_000.0
        cycles.append(elapsed_ms)
        scheduler.observe_cycle(elapsed_ms, success=success)
        resources.append(resource_sampler())
        process_samples.append(process_finder(required))
        if not success:
            break
    all_required_present = all(
        all(sample.get(pattern) for pattern in required) for sample in process_samples
    ) if required else False
    return {
        "schema": REPORT_SCHEMA,
        "status": "completed" if not failures else "failed_closed",
        "iterations_requested": iterations,
        "iterations_completed": len(cycles),
        "frame_fps_requested": frame_fps,
        "vehicle_speed_mps_requested": vehicle_speed_mps,
        "role_timing": {
            role: {
                stage: _summary(list(timings[role].get(stage, [])))
                for stage in ("preprocess", "inference", "postprocess", "total")
            }
            for role in roles
        },
        "cycle_timing": _summary(cycles),
        "scheduler": scheduler.report(),
        "required_process_patterns": list(required),
        "process_presence_samples": process_samples,
        "required_processes_present_in_every_sample": all_required_present,
        "resource_samples": resources,
        "failures": failures,
        "semantic_timing_note": (
            "semantic_binary currently reports total only; missing split fields are null, "
            "not inferred BPU latency"
        ),
        "qualification_updated": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fail-closed S100P four/five-role HBM/Qwen/SenseVoice coexistence benchmark"
    )
    parser.add_argument("--plan", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--frame-fps", type=float, default=15.0)
    parser.add_argument(
        "--vehicle-speed-mps",
        type=float,
        help="Constant synchronized speed scenario for spatial-sampling/load measurement",
    )
    parser.add_argument(
        "--require-process",
        action="append",
        default=[],
        help="literal /proc/*/cmdline substring that must remain present",
    )
    args = parser.parse_args()
    plan = load_benchmark_plan(args.plan)
    images = iter_images(Path(args.input).resolve())
    if not images:
        raise RuntimeError("benchmark input contains no supported images")
    backends = build_hbm_backends(plan)
    report = run_mixed_benchmark(
        backends,
        images,
        iterations=args.iterations,
        frame_fps=args.frame_fps,
        vehicle_speed_mps=args.vehicle_speed_mps,
        require_processes=args.require_process,
    )
    report["plan_path"] = plan["_plan_path"]
    report["plan_sha256"] = _sha256(Path(plan["_plan_path"]))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "output": str(output),
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
