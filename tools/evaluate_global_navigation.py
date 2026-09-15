#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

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
        description="Evaluate global navigation paths against an independent truth atlas"
    )
    parser.add_argument("--navigation-report", required=True)
    parser.add_argument("--truth-atlas", required=True)
    parser.add_argument("--truth-provenance")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--evidence-scope",
        choices=("development", "target_vehicle"),
        default="development",
    )
    parser.add_argument("--obstacle-probability", type=float, default=0.62)
    parser.add_argument("--required-static-clearance", type=float, default=0.60)
    parser.add_argument("--required-dynamic-clearance", type=float, default=1.00)
    parser.add_argument("--sample-spacing", type=float)
    parser.add_argument("--start-tolerance", type=float, default=0.20)
    parser.add_argument("--endpoint-tolerance", type=float, default=0.20)
    parser.add_argument("--maximum-goal-offset", type=float, default=2.00)
    parser.add_argument("--length-tolerance", type=float, default=0.05)
    parser.add_argument("--maximum-timestamp-delta", type=float, default=0.05)
    parser.add_argument("--maximum-path-records", type=int, default=100)
    parser.add_argument("--maximum-waypoints-per-path", type=int, default=10_000)
    parser.add_argument("--maximum-total-waypoints", type=int, default=50_000)
    parser.add_argument("--maximum-samples-per-path", type=int, default=100_000)
    parser.add_argument("--maximum-total-samples", type=int, default=250_000)
    parser.add_argument("--maximum-truth-window-cells", type=int, default=2_500_000)
    parser.add_argument(
        "--allow-unobserved-truth-development",
        action="store_true",
        help="development-only; target_vehicle always requires observed truth",
    )
    args = parser.parse_args()

    navigation_path = Path(args.navigation_report).resolve()
    truth_atlas_path = Path(args.truth_atlas).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite navigation acceptance: {output_path}")
    if args.evidence_scope == "target_vehicle" and args.allow_unobserved_truth_development:
        raise ValueError("target_vehicle acceptance cannot allow unobserved truth")
    if args.evidence_scope == "target_vehicle" and not args.truth_provenance:
        raise ValueError("target_vehicle acceptance requires --truth-provenance")

    navigation = json.loads(navigation_path.read_text(encoding="utf-8"))
    truth_atlas = TiledSemanticMap.load(truth_atlas_path)
    truth_manifest = truth_atlas_path / "manifest.json"
    truth_manifest_sha = sha256(truth_manifest)
    if args.truth_provenance:
        provenance_path = Path(args.truth_provenance).resolve()
        truth_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if truth_provenance.get("schema") != "sanitation-global-navigation-truth/1":
            raise ValueError("truth provenance has an unsupported schema")
        if truth_provenance.get("artifact_sha256") != truth_manifest_sha:
            raise ValueError("truth provenance artifact_sha256 does not match truth atlas")
        truth_provenance = {
            **truth_provenance,
            "report_path": str(provenance_path),
            "report_sha256": sha256(provenance_path),
        }
    else:
        truth_provenance = {
            "schema": "sanitation-global-navigation-truth/1",
            "evidence_scope": "development",
            "qualified": False,
            "independent_of_planning_map": False,
            "coordinate_frame": "map",
            "source": "same_or_unqualified_atlas_software_smoke",
            "artifact_sha256": truth_manifest_sha,
        }

    report = evaluate_global_navigation(
        navigation,
        truth_atlas,
        GlobalNavigationAcceptanceConfig(
            obstacle_probability=args.obstacle_probability,
            required_static_clearance_m=args.required_static_clearance,
            required_dynamic_clearance_m=args.required_dynamic_clearance,
            sample_spacing_m=args.sample_spacing,
            start_tolerance_m=args.start_tolerance,
            endpoint_tolerance_m=args.endpoint_tolerance,
            maximum_goal_offset_m=args.maximum_goal_offset,
            length_tolerance_m=args.length_tolerance,
            maximum_timestamp_delta_s=args.maximum_timestamp_delta,
            maximum_path_records=args.maximum_path_records,
            maximum_waypoints_per_path=args.maximum_waypoints_per_path,
            maximum_total_waypoints=args.maximum_total_waypoints,
            maximum_samples_per_path=args.maximum_samples_per_path,
            maximum_total_samples=args.maximum_total_samples,
            maximum_truth_window_cells=args.maximum_truth_window_cells,
            require_observed_truth=not args.allow_unobserved_truth_development,
            evidence_scope=args.evidence_scope,
            navigation_report_sha256=sha256(navigation_path),
            truth_manifest_sha256=truth_manifest_sha,
            truth_provenance=truth_provenance,
        ),
    )
    report["artifacts"] = {
        "navigation_report": {
            "path": str(navigation_path),
            "sha256": sha256(navigation_path),
        },
        "truth_atlas_manifest": {
            "path": str(truth_manifest),
            "sha256": truth_manifest_sha,
        },
    }
    report["acceptance_id"] = GlobalNavigationAcceptance.computed_acceptance_id(report)
    GlobalNavigationAcceptance.verify_acceptance_id(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "acceptance_id": report["acceptance_id"],
        "passed": report["passed"],
        "qualified_for_target_vehicle": report["qualified_for_target_vehicle"],
        "reachable_path_count": report["aggregate"]["reachable_path_count"],
        "sample_count": report["aggregate"]["sample_count"],
    }, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
