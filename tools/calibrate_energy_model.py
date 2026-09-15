from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.energy_calibration import fit_energy_model, parse_trial
from sanitation_vision.energy_evidence import ENERGY_CALIBRATION_LIMITS
from sanitation_vision.deployment_evidence import canonical_sha256
from sanitation_vision.deployment_evidence import is_sha256
from tools.prepare_vehicle_video import sha256_file


def load_trials(path: Path) -> list:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("trials", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("energy input must be a JSON list or an object containing trials")
    return [parse_trial(row) for row in rows]


def load_target_trials(path: Path) -> tuple[list, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("evidence_scope") != "target_vehicle":
        raise ValueError("target energy input must declare evidence_scope=target_vehicle")
    rows = payload.get("trials")
    if not isinstance(rows, list):
        raise ValueError("target energy input must contain a trials list")
    normalized_rows = []
    for row in rows:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(name), str) and row[name].strip()
            for name in ("session_id", "capture_group_id")
        ):
            raise ValueError("every target energy trial requires session_id and capture_group_id")
        log = row.get("bms_log")
        if not isinstance(log, dict) or not isinstance(log.get("path"), str) or not isinstance(log.get("sha256"), str):
            raise ValueError("every target energy trial requires a hash-bound bms_log")
        log_path = Path(log["path"]).resolve()
        if not log_path.is_file() or sha256_file(log_path) != log["sha256"]:
            raise ValueError(f"target energy BMS log is missing or changed: {log_path}")
        raw = json.loads(log_path.read_text(encoding="utf-8"))
        samples = raw.get("samples") if isinstance(raw, dict) else raw
        if not isinstance(samples, list) or len(samples) < 2:
            raise ValueError(f"target energy BMS log contains too few samples: {log_path}")
        normalized = {**row, "samples": samples}
        normalized.pop("energy_wh", None)
        normalized_rows.append(normalized)
    return [parse_trial(row) for row in normalized_rows], payload


def _target_support(payload: dict, *, split: str) -> dict[str, int]:
    rows = payload["trials"]
    return {
        "trials": len(rows),
        "sessions": len({str(row["session_id"]) for row in rows}),
        "capture_groups": len({str(row["capture_group_id"]) for row in rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit nonnegative planner energy coefficients from BMS trials")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--validation", required=True, help="Independent runs not used to fit coefficients")
    parser.add_argument("--output", required=True)
    parser.add_argument("--evidence-scope", choices=("development", "target_vehicle"), default="development")
    parser.add_argument("--minimum-calibration-trials", type=int, default=8)
    parser.add_argument("--minimum-validation-trials", type=int, default=4)
    parser.add_argument("--maximum-validation-mape", type=float, default=0.15)
    parser.add_argument("--minimum-validation-r2", type=float, default=0.80)
    parser.add_argument("--maximum-design-condition", type=float, default=20.0)
    args = parser.parse_args()
    if args.evidence_scope == "target_vehicle" and (
        args.minimum_calibration_trials < ENERGY_CALIBRATION_LIMITS["minimum_calibration_trials"]
        or args.minimum_validation_trials < ENERGY_CALIBRATION_LIMITS["minimum_validation_trials"]
        or args.maximum_validation_mape > ENERGY_CALIBRATION_LIMITS["maximum_validation_mape"]
        or args.minimum_validation_r2 < ENERGY_CALIBRATION_LIMITS["minimum_validation_r2"]
        or args.maximum_design_condition > ENERGY_CALIBRATION_LIMITS["maximum_design_condition"]
    ):
        raise ValueError("target energy calibration gates may not weaken production limits")
    calibration_path = Path(args.calibration).resolve()
    validation_path = Path(args.validation).resolve()
    if args.evidence_scope == "target_vehicle":
        calibration_trials, calibration_payload = load_target_trials(calibration_path)
        validation_trials, validation_payload = load_target_trials(validation_path)
        if calibration_payload.get("dataset_fingerprint_sha256") != validation_payload.get("dataset_fingerprint_sha256"):
            raise ValueError("target energy calibration/validation datasets differ")
        if not is_sha256(calibration_payload.get("dataset_fingerprint_sha256")):
            raise ValueError("target energy inputs require a dataset fingerprint SHA-256")
        if set(row["session_id"] for row in calibration_payload["trials"]) & set(
            row["session_id"] for row in validation_payload["trials"]
        ):
            raise ValueError("target energy validation sessions must be independent")
        if set(row["capture_group_id"] for row in calibration_payload["trials"]) & set(
            row["capture_group_id"] for row in validation_payload["trials"]
        ):
            raise ValueError("target energy validation capture groups must be independent")
    else:
        calibration_trials, validation_trials = load_trials(calibration_path), load_trials(validation_path)
        calibration_payload = validation_payload = None
    report = fit_energy_model(
        calibration_trials,
        validation_trials,
        minimum_calibration_trials=args.minimum_calibration_trials,
        minimum_validation_trials=args.minimum_validation_trials,
        maximum_validation_mape=args.maximum_validation_mape,
        minimum_validation_r2=args.minimum_validation_r2,
        maximum_design_condition=args.maximum_design_condition,
    )
    report["schema"] = "sanitation-energy-calibration/2"
    report["profile"] = "acceptance"
    report["evidence_scope"] = args.evidence_scope
    report["inputs"] = {
        "calibration": {
            "path": str(calibration_path),
            "sha256": sha256_file(calibration_path),
        },
        "validation": {
            "path": str(validation_path),
            "sha256": sha256_file(validation_path),
        },
    }
    report["planner_config"] = report["coefficients"]
    report["gates"] = {
        **ENERGY_CALIBRATION_LIMITS,
        "minimum_calibration_trials": args.minimum_calibration_trials,
        "minimum_validation_trials": args.minimum_validation_trials,
        "maximum_validation_mape": args.maximum_validation_mape,
        "minimum_validation_r2": args.minimum_validation_r2,
        "maximum_design_condition": args.maximum_design_condition,
    }
    report["support"] = {
        "calibration": _target_support(calibration_payload, split="calibration") if calibration_payload else {},
        "validation": _target_support(validation_payload, split="validation") if validation_payload else {},
        "dataset_fingerprint_sha256": calibration_payload.get("dataset_fingerprint_sha256") if calibration_payload else None,
    }
    report["raw_bms_logs"] = [
        {"path": str(Path(row["bms_log"]["path"]).resolve()), "sha256": row["bms_log"]["sha256"]}
        for source in (calibration_payload, validation_payload) if source
        for row in source["trials"]
    ]
    target_checks = {
        "target_vehicle_evidence": args.evidence_scope == "target_vehicle",
        "calibration_session_count": bool(calibration_payload) and report["support"]["calibration"]["sessions"] >= ENERGY_CALIBRATION_LIMITS["minimum_calibration_sessions"],
        "validation_session_count": bool(validation_payload) and report["support"]["validation"]["sessions"] >= ENERGY_CALIBRATION_LIMITS["minimum_validation_sessions"],
        "calibration_capture_group_count": bool(calibration_payload) and report["support"]["calibration"]["capture_groups"] >= ENERGY_CALIBRATION_LIMITS["minimum_calibration_capture_groups"],
        "validation_capture_group_count": bool(validation_payload) and report["support"]["validation"]["capture_groups"] >= ENERGY_CALIBRATION_LIMITS["minimum_validation_capture_groups"],
        "independent_validation_sessions": bool(calibration_payload),
        "independent_validation_capture_groups": bool(calibration_payload),
        "raw_bms_logs_verified": bool(calibration_payload),
        "coefficients_strictly_positive": all(
            value > 0.0 for value in report["coefficients"].values()
        ),
    }
    report["checks"].update(target_checks)
    report["qualified_for_target_vehicle"] = bool(report["qualified"] and all(target_checks.values()))
    report["calibration_id"] = canonical_sha256({key: value for key, value in report.items() if key != "calibration_id"})
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError(f"refusing to overwrite existing energy calibration report: {output}")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if (report["qualified_for_target_vehicle"] if args.evidence_scope == "target_vehicle" else report["qualified"]) else 2)


if __name__ == "__main__":
    main()
