from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.motion_safety import MotionSafetyGates, analyze_motion_safety_trials


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualify localization, route tracking and emergency stop measurements")
    parser.add_argument("--input", required=True, help="JSONL with the three measurement row types")
    parser.add_argument("--output", required=True, help="New output directory; existing paths are refused")
    parser.add_argument("--evidence-scope", choices=("target_vehicle", "synthetic", "development"), required=True)
    parser.add_argument("--minimum-localization-samples", type=int, default=100)
    parser.add_argument("--minimum-tracking-samples", type=int, default=100)
    parser.add_argument("--minimum-tracking-runs", type=int, default=5)
    parser.add_argument("--minimum-dynamic-trials", type=int, default=10)
    parser.add_argument("--maximum-localization-p95-m", type=float, default=0.15)
    parser.add_argument("--maximum-tracking-p95-m", type=float, default=0.15)
    parser.add_argument("--maximum-obstacle-age-p99-s", type=float, default=0.25)
    parser.add_argument("--maximum-reaction-p95-s", type=float, default=0.20)
    parser.add_argument("--maximum-braking-p95-s", type=float, default=0.50)
    parser.add_argument("--maximum-stop-distance-p95-m", type=float, default=0.80)
    args = parser.parse_args()
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite immutable motion-safety report directory: {output}")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    gates = MotionSafetyGates(
        minimum_localization_samples=args.minimum_localization_samples,
        minimum_tracking_samples=args.minimum_tracking_samples,
        minimum_tracking_runs=args.minimum_tracking_runs,
        minimum_dynamic_trials=args.minimum_dynamic_trials,
        maximum_localization_p95_m=args.maximum_localization_p95_m,
        maximum_tracking_p95_m=args.maximum_tracking_p95_m,
        maximum_obstacle_age_p99_s=args.maximum_obstacle_age_p99_s,
        maximum_reaction_p95_s=args.maximum_reaction_p95_s,
        maximum_braking_p95_s=args.maximum_braking_p95_s,
        maximum_stop_distance_p95_m=args.maximum_stop_distance_p95_m,
    )
    reports = analyze_motion_safety_trials(rows, evidence_scope=args.evidence_scope, gates=gates)
    input_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    output.mkdir(parents=True)
    paths = {}
    for name, report in reports.items():
        report["input"] = str(source)
        report["input_sha256"] = input_sha
        report["gates"] = asdict(gates)
        path = output / f"{name}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        paths[name] = str(path)
    qualified = all(report["qualified"] for report in reports.values())
    summary = {
        "schema": "sanitation-motion-safety-bundle/1",
        "evidence_scope": args.evidence_scope,
        "input": str(source),
        "input_sha256": input_sha,
        "reports": paths,
        "qualified": qualified,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if qualified else 2)


if __name__ == "__main__":
    main()
