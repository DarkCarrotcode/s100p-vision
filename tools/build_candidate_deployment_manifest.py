from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tools.select_candidate_checkpoint import EXPECTED_CLASSES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def validate_bindings(
    selection: dict,
    thresholds: dict,
    test_report: dict,
    equivalence: dict,
    calibration: dict,
    fixed_threshold_test: dict | None = None,
    *,
    pytorch: Path,
    onnx: Path,
) -> None:
    pytorch_hash = sha256(pytorch)
    onnx_hash = sha256(onnx)
    if selection.get("schema") != "sanitation-candidate-checkpoint-selection/1":
        raise ValueError("invalid candidate checkpoint selection schema")
    if selection.get("selection_split") != "val":
        raise ValueError("candidate checkpoint must be selected on validation only")
    if tuple(selection.get("expected_runtime_classes", ())) != EXPECTED_CLASSES:
        raise ValueError("checkpoint selection does not use the fixed safe runtime classes")
    if Path(selection.get("selected_model", "")).resolve() != pytorch:
        raise ValueError("selected checkpoint path does not match the PyTorch artifact")
    if selection.get("selected_sha256") != pytorch_hash:
        raise ValueError("selected checkpoint hash does not match the PyTorch artifact")
    if (
        thresholds.get("schema") != "sanitation-candidate-thresholds/1"
        or thresholds.get("selection_split") != "val"
        or thresholds.get("model_sha256") != pytorch_hash
        or tuple(thresholds.get("classes", {})) != EXPECTED_CLASSES
    ):
        raise ValueError("candidate thresholds are not validation-selected and model-bound")
    if test_report.get("model_sha256") != pytorch_hash or test_report.get("split") != "test":
        raise ValueError("test diagnostic is not bound to the selected checkpoint/test split")
    if test_report.get("test_usage_policy") is None:
        raise ValueError("test diagnostic does not prohibit test-driven selection")
    if fixed_threshold_test is not None:
        if (
            fixed_threshold_test.get("schema")
            != "sanitation-candidate-fixed-threshold-test/1"
            or fixed_threshold_test.get("split") != "test"
            or fixed_threshold_test.get("model_sha256") != pytorch_hash
            or tuple(fixed_threshold_test.get("classes", {})) != EXPECTED_CLASSES
            or fixed_threshold_test.get("test_usage_policy") is None
        ):
            raise ValueError("fixed-threshold test diagnostic is not safely model-bound")
        fixed_classes = fixed_threshold_test["classes"]
        if any(
            float(fixed_classes[label].get("threshold", -1.0))
            != float(thresholds["classes"][label]["threshold"])
            for label in EXPECTED_CLASSES
        ):
            raise ValueError("fixed-threshold test diagnostic changed validation thresholds")
    if Path(equivalence.get("pytorch", "")).resolve() != pytorch:
        raise ValueError("export equivalence is not bound to the selected checkpoint")
    if Path(equivalence.get("onnx", "")).resolve() != onnx:
        raise ValueError("export equivalence is not bound to the ONNX artifact")
    if equivalence.get("onnx_sha256") != onnx_hash or equivalence.get("passed") is not True:
        raise ValueError("ONNX hash/equivalence check is invalid")
    images = calibration.get("images")
    if not isinstance(images, list) or len(images) < 20:
        raise ValueError("PTQ calibration manifest must contain at least 20 training images")
    for row in images:
        image = Path(row.get("destination", "")).resolve()
        if not image.is_file() or row.get("sha256") != sha256(image):
            raise ValueError(f"PTQ calibration image hash mismatch: {image}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a hash-bound pLitter candidate deployment handoff")
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--threshold-report", required=True, type=Path)
    parser.add_argument("--test-report", required=True, type=Path)
    parser.add_argument("--fixed-threshold-test-report", type=Path)
    parser.add_argument("--equivalence-report", required=True, type=Path)
    parser.add_argument("--calibration-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    paths = {
        "pytorch": args.pytorch.resolve(),
        "onnx": args.onnx.resolve(),
        "selection_report": args.selection_report.resolve(),
        "threshold_report": args.threshold_report.resolve(),
        "test_report": args.test_report.resolve(),
        "equivalence_report": args.equivalence_report.resolve(),
        "calibration_manifest": args.calibration_manifest.resolve(),
    }
    if args.fixed_threshold_test_report:
        paths["fixed_threshold_test_report"] = args.fixed_threshold_test_report.resolve()
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{name} does not exist: {path}")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite deployment manifest: {output}")

    selection = read_json(paths["selection_report"])
    thresholds = read_json(paths["threshold_report"])
    test_report = read_json(paths["test_report"])
    equivalence = read_json(paths["equivalence_report"])
    calibration = read_json(paths["calibration_manifest"])
    fixed_threshold_test = (
        read_json(paths["fixed_threshold_test_report"])
        if "fixed_threshold_test_report" in paths else None
    )
    validate_bindings(
        selection,
        thresholds,
        test_report,
        equivalence,
        calibration,
        fixed_threshold_test,
        pytorch=paths["pytorch"],
        onnx=paths["onnx"],
    )
    manifest = {
        "schema": "sanitation-candidate-deployment-handoff/1",
        "runtime_role": "candidate_search_and_bin_obstacle_only",
        "classes": list(EXPECTED_CLASSES),
        "input_shape_nchw": [1, 3, 640, 640],
        "floating_compute_gflops": 6.4,
        "artifacts": {
            name: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
            for name, path in paths.items()
        },
        "validation_selection": selection["selected_aggregate"],
        "validation_thresholds": {
            "values": {
                label: thresholds["classes"][label]["threshold"]
                for label in EXPECTED_CLASSES
            },
            "metrics": {
                label: thresholds["classes"][label]["validation"]
                for label in EXPECTED_CLASSES
            },
            "all_recall_constraints_met": thresholds["all_recall_constraints_met"],
            "deployment_policy": (
                "fail closed by default; an unmet public validation gate may be overridden only "
                "with the explicit software-smoke CLI flag"
            ),
        },
        "test_diagnostic": {
            "overall": test_report["validation"],
            "per_class": test_report["per_class_validation"],
            "policy": test_report["test_usage_policy"],
        },
        "fixed_threshold_test_diagnostic": (
            {
                "micro": fixed_threshold_test["micro"],
                "classes": fixed_threshold_test["classes"],
                "policy": fixed_threshold_test["test_usage_policy"],
            }
            if fixed_threshold_test is not None else None
        ),
        "export": {
            "format": "D-Robotics split-head floating ONNX",
            "output_shapes": [
                [1, 80, 80, 4], [1, 80, 80, 64],
                [1, 40, 40, 4], [1, 40, 40, 64],
                [1, 20, 20, 4], [1, 20, 20, 64],
            ],
            "equivalence_passed": True,
        },
        "safety_policy": (
            "candidate_* output may populate only the expiring candidate map layer. It cannot "
            "create a cleaning target until traversable-surface, cleaner-capacity, and hazard-clear "
            "evidence all pass in a hash-bound promotion receipt. Bin is conservative obstacle evidence."
        ),
        "qualification": {
            "public_candidate_data_accuracy": "diagnostic_only",
            "target_vehicle_accuracy": "not_run",
            "openexplore_nash_m_int8_compile": "not_run",
            "final_hbm_validation": "not_run",
            "s100p_board_benchmark": "not_run",
            "qwen_concurrency_benchmark": "not_run",
            "authorized_for_autonomous_cleaning": False,
            "candidate_validation_recall_constraints": (
                "passed" if thresholds["all_recall_constraints_met"] else "failed"
            ),
        },
        "next_gate": (
            "Compile the bound ONNX with OpenExplore nash-m INT8 using only the bound training "
            "calibration set, regenerate validation predictions from the final HBM, then run S100P "
            "A-E latency/power tests concurrently with the exact Qwen model."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
