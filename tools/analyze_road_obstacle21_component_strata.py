from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


BINS = (
    ("tiny_le_256", 0, 256),
    ("small_257_1024", 257, 1024),
    ("medium_1025_4096", 1025, 4096),
    ("large_gt_4096", 4097, None),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def area_bin(area: int) -> str:
    if area <= 0:
        raise ValueError("component area must be positive")
    for name, lower, upper in BINS:
        if area >= lower and (upper is None or area <= upper):
            return name
    raise AssertionError("component area did not match a configured bin")


def parse_candidate(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError("candidate must use NAME=REPORT")
    name, path = raw.split("=", 1)
    if not name or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for character in name):
        raise ValueError("candidate name must use lowercase ASCII letters, digits, underscores, or hyphens")
    return name, Path(path).resolve()


def summarize_components(components: list[dict], candidate_names: list[str]) -> dict:
    by_bin = {}
    for bin_name, _, _ in BINS:
        selected = [row for row in components if row["area_bin"] == bin_name]
        by_bin[bin_name] = {
            "truth_components": len(selected),
            "area_pixels_min": min((row["area_pixels"] for row in selected), default=None),
            "area_pixels_max": max((row["area_pixels"] for row in selected), default=None),
            "candidates": {
                name: {
                    "touched": sum(row["candidate_best_iou"][name] > 0 for row in selected),
                    "recalled_iou_0_25": sum(row["candidate_best_iou"][name] >= 0.25 for row in selected),
                    "recalled_iou_0_50": sum(row["candidate_best_iou"][name] >= 0.50 for row in selected),
                }
                for name in candidate_names
            },
        }
    return by_bin


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Size-stratify frozen RoadObstacle21 candidate component results"
    )
    parser.add_argument("--audit-report", required=True, type=Path)
    parser.add_argument("--candidate", required=True, action="append")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit_path = args.audit_report.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("schema") != "road-obstacle21-audit/1":
        raise ValueError("unsupported RoadObstacle21 audit schema")
    if audit.get("usage", {}).get("candidate_training_eligible") is not False:
        raise ValueError("public validation must remain ineligible for training")

    candidate_pairs = [parse_candidate(value) for value in args.candidate]
    if len({name for name, _ in candidate_pairs}) != len(candidate_pairs):
        raise ValueError("candidate names must be unique")
    candidates = {}
    report_rows = {}
    expected_ids = {row["id"] for row in audit["records"]}
    for name, path in candidate_pairs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") not in {
            "road-obstacle21-candidate-evaluation/1",
            "road-obstacle21-fixed-split-head-onnx-evaluation/1",
            "road-obstacle21-preregistered-tiled-onnx-evaluation/1",
        }:
            raise ValueError(f"unsupported candidate report: {name}")
        if payload.get("dataset_manifest_sha256") != audit["integrity"]["manifest_sha256"]:
            raise ValueError(f"candidate is bound to another dataset: {name}")
        if payload.get("threshold_selection_eligible") is not False:
            raise ValueError(f"candidate report may not select thresholds: {name}")
        if payload.get("motion_authorized") is not False:
            raise ValueError(f"candidate report must not authorize motion: {name}")
        rows = {row["id"]: row for row in payload["per_image"]}
        if set(rows) != expected_ids:
            raise ValueError(f"candidate image set differs from audit: {name}")
        model_path = Path(payload["model"])
        if not model_path.is_file() or sha256_file(model_path) != payload["model_sha256"]:
            raise ValueError(f"candidate model is missing or changed: {name}")
        parameters = payload["parameters"]
        if payload["schema"] == "road-obstacle21-candidate-evaluation/1":
            input_size = parameters["image_size"]
            thresholds = parameters["class_thresholds"]
            latency_key = "host_gpu_model_mean_ms"
            latency_value = payload["latency_ms"]["model_mean"]
            runtime = "ultralytics-pytorch"
        elif payload["schema"] == "road-obstacle21-fixed-split-head-onnx-evaluation/1":
            input_size = parameters["fixed_input_shape_nchw"][2:]
            thresholds = {"road_hazard": parameters["confidence"]}
            latency_key = "host_onnxruntime_cpu_mean_ms"
            latency_value = payload["host_onnxruntime_cpu_latency_ms"]["mean"]
            runtime = parameters["runtime"]
        else:
            input_size = [640, 640]
            thresholds = {"road_hazard": parameters["confidence"]}
            latency_key = "host_total_view_pipeline_mean_ms"
            latency_value = payload["host_total_view_pipeline_latency_ms"]["mean"]
            runtime = "onnxruntime-cpu-preregistered-full-plus-two-horizontal-views"
        candidates[name] = {
            "report": str(path),
            "report_sha256": sha256_file(path),
            "model": str(model_path.resolve()),
            "model_sha256": payload["model_sha256"],
            "model_bytes": model_path.stat().st_size,
            "model_names": payload.get("model_names", {"0": "road_hazard"}),
            "runtime": runtime,
            "input_size": input_size,
            "frozen_thresholds": thresholds,
            "pixel_micro": payload["pixel_micro"],
            "component_recall": payload["component_recall"],
            latency_key: latency_value,
            "host_latency_is_not_s100p": True,
        }
        if payload["schema"] == "road-obstacle21-preregistered-tiled-onnx-evaluation/1":
            candidates[name]["model_calls_per_landscape_image"] = 3
            candidates[name]["nominal_landscape_theoretical_gflops"] = payload[
                "nominal_landscape_theoretical_gflops"
            ]
        report_rows[name] = rows

    components = []
    for audit_row in audit["records"]:
        with Image.open(audit_row["label_path"]) as handle:
            label = np.asarray(handle)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (label == 1).astype(np.uint8), connectivity=8
        )
        expected_count = count - 1
        for name in candidates:
            best = report_rows[name][audit_row["id"]]["components"]["best_truth_ious"]
            if len(best) != expected_count:
                raise ValueError(f"component ordering/count mismatch: {name} {audit_row['id']}")
        for component_id in range(1, count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            components.append({
                "image_id": audit_row["id"],
                "component_index": component_id - 1,
                "area_pixels": area,
                "area_fraction_valid_image": area / int(np.count_nonzero(label != 255)),
                "area_bin": area_bin(area),
                "bbox_xywh": [int(value) for value in stats[component_id, :4]],
                "centroid_xy": [float(value) for value in centroids[component_id]],
                "candidate_best_iou": {
                    name: float(
                        report_rows[name][audit_row["id"]]["components"]["best_truth_ious"][component_id - 1]
                    )
                    for name in candidates
                },
            })

    names = list(candidates)
    hit_sets = {
        name: {
            (row["image_id"], row["component_index"])
            for row in components
            if row["candidate_best_iou"][name] >= 0.25
        }
        for name in names
    }
    pairwise = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            pairwise[f"{left}__{right}"] = {
                "both": len(hit_sets[left] & hit_sets[right]),
                f"{left}_only": len(hit_sets[left] - hit_sets[right]),
                f"{right}_only": len(hit_sets[right] - hit_sets[left]),
                "oracle_either": len(hit_sets[left] | hit_sets[right]),
                "oracle_either_recall": len(hit_sets[left] | hit_sets[right]) / len(components),
            }
    all_union = set().union(*hit_sets.values())
    output = {
        "schema": "road-obstacle21-component-strata-comparison/1",
        "scope": "post-hoc descriptive analysis of already opened public validation; not threshold selection",
        "audit_report": str(audit_path),
        "audit_report_sha256": sha256_file(audit_path),
        "truth_components": len(components),
        "area_bins": [
            {"name": name, "minimum_inclusive": lower, "maximum_inclusive": upper}
            for name, lower, upper in BINS
        ],
        "candidates": candidates,
        "by_area_bin": summarize_components(components, names),
        "pairwise_iou_0_25": pairwise,
        "oracle_any_candidate": {
            "recalled": len(all_union),
            "recall": len(all_union) / len(components),
            "warning": "An oracle that chooses a successful model after truth is known is not an implementable ensemble.",
        },
        "components": components,
        "qualification": {
            "candidate_training_eligible": False,
            "threshold_selection_eligible": False,
            "target_vehicle_deployment_eligible": False,
            "motion_authorized": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "truth_components": len(components),
        "by_area_bin": output["by_area_bin"],
        "pairwise_iou_0_25": pairwise,
        "oracle_any_candidate": output["oracle_any_candidate"],
        "output": str(args.output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
