#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from sanitation_vision.global_navigation_evaluation import (
    GlobalNavigationAcceptance,
    GlobalNavigationAcceptanceConfig,
    evaluate_global_navigation,
)
from sanitation_vision.tiled_mapping import TiledSemanticMap


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create same-map and hidden-obstacle global navigation acceptance fixtures"
    )
    parser.add_argument("--navigation-report", required=True)
    parser.add_argument("--planning-atlas", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    navigation_path = Path(args.navigation_report).resolve()
    planning_atlas_path = Path(args.planning_atlas).resolve()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    navigation = json.loads(navigation_path.read_text(encoding="utf-8"))
    navigation_sha = sha256(navigation_path)
    atlas = TiledSemanticMap.load(planning_atlas_path)
    planning_manifest_sha = sha256(planning_atlas_path / "manifest.json")

    same_config = GlobalNavigationAcceptanceConfig(
        required_static_clearance_m=0.60,
        required_dynamic_clearance_m=1.00,
        evidence_scope="development",
        navigation_report_sha256=navigation_sha,
        truth_manifest_sha256=planning_manifest_sha,
        truth_provenance={
            "schema": "sanitation-global-navigation-truth/1",
            "evidence_scope": "development",
            "qualified": False,
            "independent_of_planning_map": False,
            "coordinate_frame": "map",
            "source": "same_planning_atlas_smoke",
            "artifact_sha256": planning_manifest_sha,
        },
    )
    same_map = evaluate_global_navigation(navigation, atlas, same_config)
    GlobalNavigationAcceptance.verify_acceptance_id(same_map)
    same_path = output / "same_map_smoke.json"
    same_path.write_text(json.dumps(same_map, ensure_ascii=False, indent=2), encoding="utf-8")

    fault_window = atlas.extract_window((40.0, 10.0), width_m=6.0, height_m=20.0)
    # Add a truth-only wall crossing the first long horizontal section. The
    # planning atlas and navigation report remain byte-for-byte unchanged.
    for y_m in (value / 5.0 for value in range(0, 101)):
        for x_m in (39.8, 40.0, 40.2):
            cell = fault_window.grid.world_to_cell(x_m, y_m)
            if cell is None:
                continue
            fault_window.grid.static_log_odds[cell] = 4.0
            fault_window.grid.static_hits[cell] = 2
            fault_window.observed_mask[cell] = True
            fault_window.grid.observed_mask[cell] = True
    fault_window.grid.revision += 1
    fault_window.grid.coverage_revision += 1
    atlas.ingest_local_grid(
        fault_window.grid,
        observed_mask=fault_window.observed_mask,
        source_id="independent-truth-hidden-wall-v1",
    )
    truth_atlas_path = output / "hidden_obstacle_truth_atlas"
    atlas.save(truth_atlas_path)
    truth_manifest_sha = sha256(truth_atlas_path / "manifest.json")
    review_window = atlas.extract_window((40.0, 5.0), width_m=20.0, height_m=12.0)
    truth_render = output / "hidden_obstacle_path_overlay.png"
    review_window.grid.render(truth_render)
    rendered = Image.open(truth_render).convert("RGB")
    draw = ImageDraw.Draw(rendered)
    route = next(
        (
            path["waypoints_xy_m"]
            for path in navigation.get("paths", {}).values()
            if path.get("status") == "reachable"
        ),
        [],
    )
    pixels = []
    for point in route:
        cell = review_window.grid.world_to_cell(float(point[0]), float(point[1]))
        if cell is not None:
            pixels.append((cell[1], cell[0]))
    if len(pixels) >= 2:
        draw.line(pixels, fill=(0, 105, 255), width=2)
    static = review_window.grid.probabilities(False) >= 0.62
    for point in route:
        cell = review_window.grid.world_to_cell(float(point[0]), float(point[1]))
        if cell is not None and static[cell]:
            row, col = cell
            draw.ellipse((col - 3, row - 3, col + 3, row + 3), fill=(255, 0, 255))
    rendered = rendered.resize(
        (rendered.width * 5, rendered.height * 5),
        resample=Image.Resampling.NEAREST,
    )
    rendered.save(truth_render)
    fault_config = GlobalNavigationAcceptanceConfig(
        required_static_clearance_m=0.60,
        required_dynamic_clearance_m=1.00,
        evidence_scope="development",
        navigation_report_sha256=navigation_sha,
        truth_manifest_sha256=truth_manifest_sha,
        truth_provenance={
            "schema": "sanitation-global-navigation-truth/1",
            "evidence_scope": "synthetic_fault_injection",
            "qualified": False,
            "independent_of_planning_map": True,
            "coordinate_frame": "map",
            "source": "truth_only_hidden_wall_fixture",
            "artifact_sha256": truth_manifest_sha,
        },
    )
    fault = evaluate_global_navigation(navigation, atlas, fault_config)
    GlobalNavigationAcceptance.verify_acceptance_id(fault)
    fault_path = output / "hidden_obstacle_rejection.json"
    fault_path.write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "schema": "sanitation-global-navigation-acceptance-demo/1",
        "evidence_scope": "synthetic_software_regression",
        "navigation_report": {
            "path": str(navigation_path),
            "sha256": navigation_sha,
        },
        "checks": {
            "same_map_smoke_passes_geometry": same_map["passed"] is True,
            "same_map_never_qualifies_target_vehicle": same_map["qualified_for_target_vehicle"] is False,
            "truth_only_hidden_obstacle_rejects_old_path": fault["passed"] is False,
            "planning_inputs_remain_unchanged": (
                sha256(navigation_path) == navigation_sha
                and planning_manifest_sha == sha256(planning_atlas_path / "manifest.json")
            ),
        },
        "same_map": {
            "acceptance_id": same_map["acceptance_id"],
            "sample_count": same_map["aggregate"]["sample_count"],
        },
        "hidden_obstacle": {
            "acceptance_id": fault["acceptance_id"],
            "static_clearance_violations": fault["aggregate"]["static_clearance_violations"],
            "minimum_clearance_by_region_m": {
                region_id: item.get("minimum_static_clearance_lower_bound_m")
                for region_id, item in fault["paths"].items()
                if item.get("evaluated")
            },
            "truth_manifest_sha256": truth_manifest_sha,
        },
        "artifacts": {
            "same_map_smoke": {"path": str(same_path), "sha256": sha256(same_path)},
            "hidden_obstacle_rejection": {"path": str(fault_path), "sha256": sha256(fault_path)},
            "hidden_obstacle_truth_manifest": {
                "path": str(truth_atlas_path / "manifest.json"),
                "sha256": truth_manifest_sha,
            },
            "hidden_obstacle_path_overlay": {
                "path": str(truth_render),
                "sha256": sha256(truth_render),
            },
        },
        "limitations": [
            "The hidden obstacle is synthetic and only validates failure-closed acceptance logic.",
            "Target-vehicle qualification requires independent survey/lidar truth, synchronized timestamps, and a qualified global planner.",
        ],
    }
    summary_path = output / "report.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["checks"], ensure_ascii=False))
    if not all(summary["checks"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
