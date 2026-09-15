from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.deployment_evidence import canonical_sha256, sha256_file
from sanitation_vision.energy_evidence import validate_supervised_trial_run_report
from sanitation_vision.trial_execution import (
    EXECUTION_LIMITS,
    EXECUTION_RECEIPT_SCHEMA,
    analyze_supervised_trial_execution,
)


def _reference(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an immutable supervised-trial receipt from MCU ACK, odometry and BMS logs"
    )
    parser.add_argument("--sequence-run-report", required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--ack-log", required=True)
    parser.add_argument("--odometry", required=True)
    parser.add_argument("--bms-log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-odometry-samples", type=int, default=10)
    parser.add_argument("--maximum-odometry-gap-s", type=float, default=0.20)
    parser.add_argument("--maximum-bms-gap-s", type=float, default=1.0)
    parser.add_argument("--maximum-distance-relative-error", type=float, default=0.05)
    parser.add_argument("--maximum-distance-absolute-error-m", type=float, default=0.20)
    args = parser.parse_args()
    if (
        args.minimum_odometry_samples < EXECUTION_LIMITS["minimum_odometry_samples"]
        or args.maximum_odometry_gap_s > EXECUTION_LIMITS["maximum_odometry_gap_s"]
        or args.maximum_bms_gap_s > EXECUTION_LIMITS["maximum_bms_gap_s"]
        or args.maximum_distance_relative_error > EXECUTION_LIMITS["maximum_distance_relative_error"]
        or args.maximum_distance_absolute_error_m > EXECUTION_LIMITS["maximum_distance_absolute_error_m"]
    ):
        raise ValueError("execution receipt gates may not weaken production limits")

    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"refusing to overwrite existing execution receipt: {output}")
    run_path = Path(args.sequence_run_report).resolve()
    run_reference = _reference(run_path)
    run_payload = json.loads(run_path.read_text(encoding="utf-8"))
    energy = run_payload.get("energy_calibration") if isinstance(run_payload, dict) else None
    board = run_payload.get("board_acceptance") if isinstance(run_payload, dict) else None
    if not isinstance(energy, dict) or not isinstance(board, dict):
        raise ValueError("supervised run lacks energy/board acceptance provenance")
    run = validate_supervised_trial_run_report(
        run_reference,
        expected_trial_id=args.trial_id,
        energy_calibration_sha256=str(energy.get("sha256", "")),
        board_acceptance_sha256=str(board.get("sha256", "")),
    )
    plan_path = Path(run["plan"]["path"])
    ack_path = Path(args.ack_log).resolve()
    odometry_path = Path(args.odometry).resolve()
    bms_path = Path(args.bms_log).resolve()
    references = {
        "sequence_run_report": run_reference,
        "plan": _reference(plan_path),
        "ack_log": _reference(ack_path),
        "odometry": _reference(odometry_path),
        "bms_log": _reference(bms_path),
    }
    analysis = analyze_supervised_trial_execution(
        json.loads(plan_path.read_text(encoding="utf-8")),
        ack_path.read_bytes(),
        json.loads(odometry_path.read_text(encoding="utf-8")),
        json.loads(bms_path.read_text(encoding="utf-8")),
        minimum_odometry_samples=args.minimum_odometry_samples,
        maximum_odometry_gap_s=args.maximum_odometry_gap_s,
        maximum_bms_gap_s=args.maximum_bms_gap_s,
        maximum_distance_relative_error=args.maximum_distance_relative_error,
        maximum_distance_absolute_error_m=args.maximum_distance_absolute_error_m,
    )
    report = {
        "schema": EXECUTION_RECEIPT_SCHEMA,
        "evidence_scope": "supervised_trial",
        "trial_id": args.trial_id,
        "sequence_run_content_id": run["run_content_id"],
        "planner_id": run["planner_identity"]["planner_id"],
        **analysis,
        "inputs": references,
        "scope": (
            "Proof that the exact supervised MCU plan completed with matching ACKs, "
            "bounded odometry deviation and BMS coverage. It is one paired-route run, "
            "not a production energy-saving claim."
        ),
    }
    report["receipt_id"] = canonical_sha256(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["qualified"] else 2)


if __name__ == "__main__":
    main()
