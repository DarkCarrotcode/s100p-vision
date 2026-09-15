from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.speed_calibration import (
    MOTION_PROFILE_LIMITS,
    SpeedCalibrationGates,
    analyze_speed_and_cleaning_trials,
    target_motion_gates,
)
from sanitation_vision.deployment_evidence import canonical_sha256, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualify braking-preview and effective cleaning-speed limits")
    parser.add_argument("--input", required=True, help="JSONL with speed_step and cleaning_trial rows")
    parser.add_argument("--output", required=True, help="New immutable report JSON")
    parser.add_argument("--evidence-scope", choices=("target_vehicle", "development", "synthetic"), required=True)
    parser.add_argument("--minimum-speed-step-trials", type=int, default=10)
    parser.add_argument("--minimum-cleaning-trials-per-speed", type=int, default=6)
    parser.add_argument("--minimum-presented-items-per-speed", type=int, default=100)
    parser.add_argument("--minimum-cleaning-materials-per-speed", type=int, default=3)
    parser.add_argument("--minimum-surface-conditions-per-speed", type=int, default=2)
    parser.add_argument("--minimum-presented-items-per-material", type=int, default=20)
    parser.add_argument("--minimum-presented-items-per-surface-condition", type=int, default=20)
    parser.add_argument("--minimum-presented-items-per-material-surface", type=int, default=10)
    parser.add_argument("--maximum-latency-p95-s", type=float, default=0.30)
    parser.add_argument("--minimum-deceleration-p05-mps2", type=float, default=0.40)
    parser.add_argument("--minimum-pickup-rate", type=float, default=0.95)
    args = parser.parse_args()
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite immutable motion-profile report: {output}")
    if not source.is_file():
        raise FileNotFoundError(f"motion-profile input does not exist: {source}")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    gates = SpeedCalibrationGates(
        minimum_speed_step_trials=args.minimum_speed_step_trials,
        minimum_cleaning_trials_per_speed=args.minimum_cleaning_trials_per_speed,
        minimum_presented_items_per_speed=args.minimum_presented_items_per_speed,
        minimum_cleaning_materials_per_speed=args.minimum_cleaning_materials_per_speed,
        minimum_surface_conditions_per_speed=args.minimum_surface_conditions_per_speed,
        minimum_presented_items_per_material=args.minimum_presented_items_per_material,
        minimum_presented_items_per_surface_condition=args.minimum_presented_items_per_surface_condition,
        minimum_presented_items_per_material_surface=args.minimum_presented_items_per_material_surface,
        maximum_latency_p95_s=args.maximum_latency_p95_s,
        minimum_deceleration_p05_mps2=args.minimum_deceleration_p05_mps2,
        minimum_pickup_rate=args.minimum_pickup_rate,
    )
    if args.evidence_scope == "target_vehicle":
        target_motion_gates({name: getattr(gates, name) for name in MOTION_PROFILE_LIMITS})
    report = analyze_speed_and_cleaning_trials(
        rows,
        evidence_scope=args.evidence_scope,
        gates=gates,
    )
    report["input"] = {"path": str(source), "sha256": sha256_file(source)}
    report["report_id"] = canonical_sha256(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["qualified"] else 2)


if __name__ == "__main__":
    main()
