from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import sha256


def read_object(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def validate_profile(path: Path) -> dict:
    profile = read_object(path)
    artifacts = profile.get("artifacts", {})
    qualification = profile.get("qualification", {})
    if (
        profile.get("schema") != "sanitation-candidate-s100p-profile-handoff/1"
        or profile.get("public_test_evaluated_for_this_candidate") is not False
        or tuple(profile.get("classes", ())) != EXPECTED_CLASSES
        or qualification.get("deployment_eligible") is not False
        or qualification.get("authorized_for_autonomous_cleaning") is not False
        or qualification.get("motion_authorized") is not False
    ):
        raise ValueError(f"unsafe or incompatible candidate profile: {path}")
    required = {
        "pytorch",
        "onnx",
        "dataset",
        "dataset_report",
        "equivalence_report",
        "onnx_validation_report",
        "onnx_threshold_report",
    }
    if not required.issubset(artifacts):
        raise ValueError(f"candidate profile is missing required artifacts: {path}")
    for name, row in artifacts.items():
        artifact = Path(row.get("path", "")).resolve()
        if (
            not artifact.is_file()
            or sha256(artifact) != row.get("sha256")
            or artifact.stat().st_size != row.get("bytes")
        ):
            raise ValueError(f"candidate artifact binding failed for {name}: {artifact}")
    threshold_report = read_object(Path(artifacts["onnx_threshold_report"]["path"]))
    validation_report = read_object(Path(artifacts["onnx_validation_report"]["path"]))
    if (
        threshold_report.get("schema") != "sanitation-candidate-onnx-thresholds/1"
        or threshold_report.get("public_test_evaluated") is not False
        or threshold_report.get("all_recall_constraints_met") is not True
        or tuple(threshold_report.get("classes", {})) != EXPECTED_CLASSES
        or validation_report.get("schema") != "sanitation-candidate-onnx-validation/1"
        or validation_report.get("public_test_evaluated") is not False
        or validation_report.get("split") != "val"
    ):
        raise ValueError(f"candidate runtime evidence is not validation-only and sealed: {path}")
    if (
        artifacts["dataset"]["sha256"] != threshold_report.get("dataset_yaml_sha256")
        or artifacts["dataset_report"]["sha256"]
        != threshold_report.get("dataset_report_sha256")
        or artifacts["onnx"]["sha256"] != threshold_report.get("onnx_sha256")
        or artifacts["pytorch"]["sha256"] != threshold_report.get("pytorch_sha256")
    ):
        raise ValueError(f"candidate runtime evidence hash chain failed: {path}")
    return {
        "profile": profile,
        "profile_path": path,
        "threshold_report": threshold_report,
        "validation_report": validation_report,
    }


def candidate_summary(bundle: dict) -> dict:
    profile = bundle["profile"]
    threshold_report = bundle["threshold_report"]
    validation_report = bundle["validation_report"]
    artifacts = profile["artifacts"]
    return {
        "profile_manifest": {
            "path": str(bundle["profile_path"]),
            "sha256": sha256(bundle["profile_path"]),
        },
        "input_shape_nchw": profile["input_shape_nchw"],
        "pytorch": artifacts["pytorch"],
        "onnx": artifacts["onnx"],
        "runtime_thresholds": {
            name: threshold_report["classes"][name]["threshold"]
            for name in EXPECTED_CLASSES
        },
        "validation_micro": threshold_report["micro"],
        "validation_by_class": {
            name: threshold_report["classes"][name]["validation"]
            for name in EXPECTED_CLASSES
        },
        "all_recall_constraints_met": threshold_report["all_recall_constraints_met"],
        "host_cpu_timing_ms": validation_report["host_cpu_timing_ms"],
        "runtime_evidence": {
            name: artifacts[name]
            for name in (
                "equivalence_report",
                "onnx_validation_report",
                "onnx_threshold_report",
            )
        },
    }


def build_comparison(baseline_path: Path, candidate_path: Path) -> dict:
    baseline_bundle = validate_profile(baseline_path.resolve())
    candidate_bundle = validate_profile(candidate_path.resolve())
    baseline = candidate_summary(baseline_bundle)
    candidate = candidate_summary(candidate_bundle)
    baseline_profile = baseline_bundle["profile"]
    candidate_profile = candidate_bundle["profile"]
    if (
        baseline_profile["artifacts"]["dataset"]["sha256"]
        != candidate_profile["artifacts"]["dataset"]["sha256"]
        or baseline_profile["artifacts"]["dataset_report"]["sha256"]
        != candidate_profile["artifacts"]["dataset_report"]["sha256"]
        or baseline_profile.get("preprocess") != candidate_profile.get("preprocess")
    ):
        raise ValueError("profiles are not comparable on the same dataset and preprocessing contract")
    base_micro = baseline["validation_micro"]
    cand_micro = candidate["validation_micro"]
    base_timing = baseline["host_cpu_timing_ms"]
    cand_timing = candidate["host_cpu_timing_ms"]
    inference_ratio = cand_timing["inference_mean"] / base_timing["inference_mean"]
    f1_delta = cand_micro["f1"] - base_micro["f1"]
    return {
        "schema": "sanitation-candidate-runtime-resolution-comparison/1",
        "selection_split": "val",
        "public_test_evaluated": False,
        "common_contract": {
            "dataset_sha256": baseline_profile["artifacts"]["dataset"]["sha256"],
            "dataset_report_sha256": baseline_profile["artifacts"]["dataset_report"]["sha256"],
            "validation_images": baseline_bundle["threshold_report"]["validation_images"],
            "preprocess": baseline_profile["preprocess"],
            "decoder": baseline_profile["postprocess"]["decoder"],
            "nms_iou": baseline_profile["postprocess"]["nms_iou"],
            "threshold_selection": "per-class maximum validation F1 with recall >= 0.50",
        },
        "baseline_640": baseline,
        "candidate_960": candidate,
        "candidate_960_minus_baseline_640": {
            "tp": cand_micro["tp"] - base_micro["tp"],
            "fp": cand_micro["fp"] - base_micro["fp"],
            "fn": cand_micro["fn"] - base_micro["fn"],
            "precision": cand_micro["precision"] - base_micro["precision"],
            "recall": cand_micro["recall"] - base_micro["recall"],
            "f1": f1_delta,
            "host_cpu_preprocess_mean_ms": (
                cand_timing["preprocess_mean"] - base_timing["preprocess_mean"]
            ),
            "host_cpu_inference_mean_ms": (
                cand_timing["inference_mean"] - base_timing["inference_mean"]
            ),
            "host_cpu_inference_mean_ratio": inference_ratio,
        },
        "board_profile_decision": {
            "retain_640_for_s100p_A_to_E": True,
            "retain_960_for_s100p_A_to_E": f1_delta > 0,
            "reason": (
                "960 improves validation-only runtime F1 and precision but costs substantially more "
                "host CPU inference time; retain both until exact HBM/Qwen A-E measurements."
                if f1_delta > 0
                else "960 does not improve validation-only runtime F1; prefer 640 for first board profile."
            ),
            "preferred_first_board_compile": "baseline_640",
        },
        "qualification": {
            "host_cpu_timing_is_board_evidence": False,
            "openexplore_int8_hbm": "not_run",
            "s100p_A_to_E": "not_run",
            "qwen_concurrency": "not_run",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "authorized_for_autonomous_cleaning": False,
            "motion_authorized": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare hash-bound 640/960 candidate profiles on the same runtime validation chain"
    )
    parser.add_argument("--baseline-profile", required=True, type=Path)
    parser.add_argument("--candidate-profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite comparison evidence: {output}")
    payload = build_comparison(args.baseline_profile, args.candidate_profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "sha256": sha256(output),
        "delta": payload["candidate_960_minus_baseline_640"],
        "decision": payload["board_profile_decision"],
        "qualification": payload["qualification"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
