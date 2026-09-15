from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

from .backends.onnx_binary_semantic_backend import OnnxBinarySemanticBackend
from .leaf_onnx_replay import run_leaf_onnx_replay


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    rank = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[rank]


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_kind.setdefault(
            str(row["kind"]),
            {"frames": 0, "frames_with_raw": 0, "frames_with_map_candidate": 0,
             "raw_detections": 0, "map_candidate_detections": 0},
        )
        bucket["frames"] += 1
        bucket["frames_with_raw"] += int(row["raw_detections"] > 0)
        bucket["frames_with_map_candidate"] += int(row["map_candidate_detections"] > 0)
        bucket["raw_detections"] += int(row["raw_detections"])
        bucket["map_candidate_detections"] += int(row["map_candidate_detections"])
    leaf_ms = [float(row["leaf_total_ms"]) for row in rows]
    surface_ms = [float(row["surface_total_ms"]) for row in rows]
    combined_ms = [left + right for left, right in zip(leaf_ms, surface_ms)]
    return {
        "frames": len(rows),
        "frames_with_raw": sum(row["raw_detections"] > 0 for row in rows),
        "frames_with_map_candidate": sum(row["map_candidate_detections"] > 0 for row in rows),
        "raw_detections": sum(int(row["raw_detections"]) for row in rows),
        "map_candidate_detections": sum(int(row["map_candidate_detections"]) for row in rows),
        "by_manifest_kind": by_kind,
        "host_cpu_timing_ms": {
            "leaf_mean": mean(leaf_ms) if leaf_ms else None,
            "leaf_median": median(leaf_ms) if leaf_ms else None,
            "leaf_p95_nearest_rank": _percentile(leaf_ms, 0.95),
            "surface_mean": mean(surface_ms) if surface_ms else None,
            "surface_median": median(surface_ms) if surface_ms else None,
            "surface_p95_nearest_rank": _percentile(surface_ms, 0.95),
            "sequential_combined_mean": mean(combined_ms) if combined_ms else None,
            "sequential_combined_p95_nearest_rank": _percentile(combined_ms, 0.95),
        },
    }


def run_batch(
    subset_manifest: str | Path,
    output_directory: str | Path,
    *,
    leaf_backend: Any,
    surface_backend: Any,
    confidence: float = 0.65,
    minimum_component_area_px: int = 400,
    minimum_traversable_probability: float = 0.80,
    minimum_valid_contact_fraction: float = 0.80,
    context_ring_fraction: float = 0.10,
    context_ring_min_px: int = 6,
    context_ring_max_px: int = 48,
) -> dict[str, Any]:
    manifest_path = Path(subset_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("subset manifest must contain non-empty records")
    root = manifest_path.parent
    output = Path(output_directory).resolve()
    reports = output / "reports"
    overlays = output / "overlays"
    reports.mkdir(parents=True, exist_ok=True)
    overlays.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        sequence = str(record["sequence"])
        stem = str(record["stem"])
        image = root / "images" / sequence / f"{stem}.png"
        if not image.is_file():
            raise FileNotFoundError(image)
        safe_stem = Path(stem).stem
        item = run_leaf_onnx_replay(
            image,
            reports / f"{index:03d}_{safe_stem}.json",
            overlays / f"{index:03d}_{safe_stem}.jpg",
            probability_backend=leaf_backend,
            surface_backend=surface_backend,
            confidence=confidence,
            minimum_component_area_px=minimum_component_area_px,
            minimum_traversable_probability=minimum_traversable_probability,
            minimum_valid_contact_fraction=minimum_valid_contact_fraction,
            context_ring_fraction=context_ring_fraction,
            context_ring_min_px=context_ring_min_px,
            context_ring_max_px=context_ring_max_px,
        )
        rows.append({
            "index": index,
            "sequence": sequence,
            "stem": stem,
            "kind": str(record["kind"]),
            "ground_truth_leaf_pixels": int(record["leaf_pixels"]),
            "raw_detections": int(item["detections"]),
            "map_candidate_detections": int(item["map_candidate_detections"]),
            "leaf_total_ms": float(item["event"]["timing_ms"]["total"]),
            "surface_total_ms": float(item["surface_gate"]["surface_timing_ms"]["total"]),
            "report": str(Path(item["overlay"]["path"]).parent.parent / "reports" /
                          f"{index:03d}_{safe_stem}.json"),
            "overlay": item["overlay"]["path"],
        })
    result = {
        "schema": "cleaner.vision-leaf-real-image-batch/1.0",
        "subset_manifest": {
            "path": str(manifest_path),
            "sha256": _sha256(manifest_path),
            "declared_selected_count": manifest.get("selected_count"),
            "declared_positive_count": manifest.get("positive_count"),
            "declared_negative_count": manifest.get("negative_count"),
        },
        "models": {
            "leaf": asdict(leaf_backend.model_info),
            "surface": asdict(surface_backend.model_info),
        },
        "gate": {
            "leaf_confidence": confidence,
            "minimum_component_area_px": minimum_component_area_px,
            "minimum_traversable_probability": minimum_traversable_probability,
            "minimum_valid_contact_fraction": minimum_valid_contact_fraction,
            "sampling_method": "outside_polygon_context_ring",
            "context_ring_fraction": context_ring_fraction,
            "context_ring_min_px": context_ring_min_px,
            "context_ring_max_px": context_ring_max_px,
        },
        "aggregate": aggregate_rows(rows),
        "rows": rows,
        "qualification": {
            "real_public_images_exercised": True,
            "target_vehicle_validation": False,
            "s100p_hbm_validation": False,
            "host_cpu_timing_is_board_benchmark": False,
            "positive_map_candidates_are_motion_authority": False,
            "motion_authorized": False,
        },
    }
    result_path = output / "batch_report.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch real-image leaf/surface ONNX replay")
    parser.add_argument("--subset-manifest", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--leaf-model", required=True)
    parser.add_argument("--leaf-expected-sha256", required=True)
    parser.add_argument("--surface-model", required=True)
    parser.add_argument("--surface-expected-sha256", required=True)
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--minimum-component-area-px", type=int, default=400)
    parser.add_argument("--minimum-traversable-probability", type=float, default=0.80)
    parser.add_argument("--minimum-valid-contact-fraction", type=float, default=0.80)
    parser.add_argument("--context-ring-fraction", type=float, default=0.10)
    parser.add_argument("--context-ring-min-px", type=int, default=6)
    parser.add_argument("--context-ring-max-px", type=int, default=48)
    args = parser.parse_args()
    leaf_backend = OnnxBinarySemanticBackend(
        args.leaf_model,
        expected_sha256=args.leaf_expected_sha256,
        class_names=("background", "fallen_leaf_patch"),
    )
    surface_backend = OnnxBinarySemanticBackend(
        args.surface_model,
        expected_sha256=args.surface_expected_sha256,
        class_names=("nontraversable", "traversable"),
    )
    report = run_batch(
        args.subset_manifest,
        args.output_directory,
        leaf_backend=leaf_backend,
        surface_backend=surface_backend,
        confidence=args.confidence,
        minimum_component_area_px=args.minimum_component_area_px,
        minimum_traversable_probability=args.minimum_traversable_probability,
        minimum_valid_contact_fraction=args.minimum_valid_contact_fraction,
        context_ring_fraction=args.context_ring_fraction,
        context_ring_min_px=args.context_ring_min_px,
        context_ring_max_px=args.context_ring_max_px,
    )
    print(json.dumps({
        "schema": report["schema"],
        "aggregate": report["aggregate"],
        "output": str((Path(args.output_directory).resolve() / "batch_report.json")),
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
