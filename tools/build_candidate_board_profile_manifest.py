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


def validate_profile_bindings(paths: dict[str, Path]) -> dict[str, dict]:
    payloads = {
        name: read_object(path)
        for name, path in paths.items()
        if name not in {"pytorch", "onnx", "dataset", "dataset_report"}
    }
    model_hash = sha256(paths["pytorch"])
    onnx_hash = sha256(paths["onnx"])
    dataset_hash = sha256(paths["dataset"])
    dataset_report_hash = sha256(paths["dataset_report"])
    selection = payloads["selection_report"]
    if (
        selection.get("schema") != "sanitation-candidate-checkpoint-selection/1"
        or selection.get("selection_split") != "val"
        or tuple(selection.get("expected_runtime_classes", ())) != EXPECTED_CLASSES
        or selection.get("selected_sha256") != model_hash
        or Path(selection.get("selected_model", "")).resolve() != paths["pytorch"]
    ):
        raise ValueError("invalid validation-selected model binding")
    pt_thresholds = payloads["pytorch_threshold_report"]
    if (
        pt_thresholds.get("schema") != "sanitation-candidate-thresholds/1"
        or pt_thresholds.get("selection_split") != "val"
        or pt_thresholds.get("model_sha256") != model_hash
        or tuple(pt_thresholds.get("classes", {})) != EXPECTED_CLASSES
        or pt_thresholds.get("dataset_yaml_sha256") != dataset_hash
        or pt_thresholds.get("dataset_report_sha256") != dataset_report_hash
        or pt_thresholds.get("checkpoint_selection_report_sha256")
        != sha256(paths["selection_report"])
    ):
        raise ValueError("invalid PyTorch validation threshold binding")
    equivalence = payloads["equivalence_report"]
    if (
        equivalence.get("pytorch_sha256") != model_hash
        or equivalence.get("onnx_sha256") != onnx_hash
        or Path(equivalence.get("pytorch", "")).resolve() != paths["pytorch"]
        or Path(equivalence.get("onnx", "")).resolve() != paths["onnx"]
        or equivalence.get("task") != "detect"
        or equivalence.get("passed") is not True
    ):
        raise ValueError("invalid floating split-head equivalence binding")
    onnx_validation = payloads["onnx_validation_report"]
    validation_artifacts = onnx_validation.get("artifacts", {})
    if (
        onnx_validation.get("schema") != "sanitation-candidate-onnx-validation/1"
        or onnx_validation.get("split") != "val"
        or onnx_validation.get("public_test_evaluated") is not False
        or validation_artifacts.get("pytorch", {}).get("sha256") != model_hash
        or validation_artifacts.get("onnx", {}).get("sha256") != onnx_hash
        or validation_artifacts.get("dataset", {}).get("sha256") != dataset_hash
        or validation_artifacts.get("dataset_report", {}).get("sha256") != dataset_report_hash
        or validation_artifacts.get("selection_report", {}).get("sha256")
        != sha256(paths["selection_report"])
        or validation_artifacts.get("threshold_report", {}).get("sha256")
        != sha256(paths["pytorch_threshold_report"])
        or validation_artifacts.get("equivalence_report", {}).get("sha256")
        != sha256(paths["equivalence_report"])
    ):
        raise ValueError("invalid validation-only ONNX runtime report binding")
    onnx_thresholds = payloads["onnx_threshold_report"]
    if (
        onnx_thresholds.get("schema") != "sanitation-candidate-onnx-thresholds/1"
        or onnx_thresholds.get("selection_split") != "val"
        or onnx_thresholds.get("public_test_evaluated") is not False
        or onnx_thresholds.get("pytorch_sha256") != model_hash
        or onnx_thresholds.get("onnx_sha256") != onnx_hash
        or onnx_thresholds.get("dataset_yaml_sha256") != dataset_hash
        or onnx_thresholds.get("dataset_report_sha256") != dataset_report_hash
        or onnx_thresholds.get("checkpoint_selection_report_sha256")
        != sha256(paths["selection_report"])
        or onnx_thresholds.get("pytorch_threshold_report_sha256")
        != sha256(paths["pytorch_threshold_report"])
        or onnx_thresholds.get("equivalence_report_sha256")
        != sha256(paths["equivalence_report"])
        or tuple(onnx_thresholds.get("classes", {})) != EXPECTED_CLASSES
        or onnx_thresholds.get("all_recall_constraints_met") is not True
    ):
        raise ValueError("invalid validation-selected ONNX threshold binding")
    calibration = payloads["calibration_manifest"]
    images = calibration.get("images")
    if not isinstance(images, list) or len(images) < 20:
        raise ValueError("calibration manifest requires at least 20 training images")
    train_root = (paths["dataset"].parent / "images" / "train").resolve()
    sources: set[Path] = set()
    destinations: set[Path] = set()
    for row in images:
        source = Path(row.get("source_path", "")).resolve()
        destination = Path(row.get("destination", "")).resolve()
        expected_hash = row.get("sha256")
        if (
            not source.is_relative_to(train_root)
            or not source.is_file()
            or not destination.is_file()
            or source in sources
            or destination in destinations
            or sha256(source) != expected_hash
            or sha256(destination) != expected_hash
        ):
            raise ValueError(f"calibration image is not unique, train-only and hash-bound: {source}")
        sources.add(source)
        destinations.add(destination)
    if int(calibration.get("image_count", -1)) != len(images):
        raise ValueError("calibration image count does not match the manifest")
    return payloads


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a test-sealed, hash-bound pLitter ONNX handoff for S100P profiling"
    )
    parser.add_argument("--pytorch", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--pytorch-threshold-report", required=True, type=Path)
    parser.add_argument("--equivalence-report", required=True, type=Path)
    parser.add_argument("--onnx-validation-report", required=True, type=Path)
    parser.add_argument("--onnx-threshold-report", required=True, type=Path)
    parser.add_argument("--calibration-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    paths = {
        name: value.resolve()
        for name, value in {
            "pytorch": args.pytorch,
            "onnx": args.onnx,
            "dataset": args.dataset,
            "dataset_report": args.dataset_report,
            "selection_report": args.selection_report,
            "pytorch_threshold_report": args.pytorch_threshold_report,
            "equivalence_report": args.equivalence_report,
            "onnx_validation_report": args.onnx_validation_report,
            "onnx_threshold_report": args.onnx_threshold_report,
            "calibration_manifest": args.calibration_manifest,
        }.items()
    }
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"{name} does not exist: {path}")
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite board profile manifest: {output}")
    payloads = validate_profile_bindings(paths)
    onnx_thresholds = payloads["onnx_threshold_report"]
    equivalence = payloads["equivalence_report"]
    manifest = {
        "schema": "sanitation-candidate-s100p-profile-handoff/1",
        "runtime_role": "experimental_low_frequency_candidate_search_and_bin_obstacle_only",
        "classes": list(EXPECTED_CLASSES),
        "public_test_evaluated_for_this_candidate": False,
        "input_shape_nchw": equivalence["input_shape"],
        "output_shapes_nhwc": [
            row["actual_shape"] for row in equivalence["split_head_to_onnx"]
        ],
        "preprocess": {
            "resize": "aspect-preserving integer letterbox",
            "centered": True,
            "padding_rgb": [127, 127, 127],
            "normalization": "float32 RGB / 255",
        },
        "postprocess": {
            "decoder": "D-Robotics YOLO11 DFL split-head common decoder",
            "nms_iou": onnx_thresholds["nms_iou"],
            "class_thresholds": {
                label: onnx_thresholds["classes"][label]["threshold"]
                for label in EXPECTED_CLASSES
            },
            "validation_metrics": {
                label: onnx_thresholds["classes"][label]["validation"]
                for label in EXPECTED_CLASSES
            },
            "validation_micro": onnx_thresholds["micro"],
        },
        "artifacts": {
            name: {
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in paths.items()
        },
        "safety_policy": (
            "candidate_* output may populate only the expiring candidate map. It cannot become a "
            "cleaning target without hash-bound traversable-surface, cleaner-capacity and "
            "hazard-clear promotion evidence. Bin is conservative obstacle evidence."
        ),
        "qualification": {
            "floating_split_head_equivalence": "passed",
            "floating_onnx_validation_recall_constraints": "passed",
            "openexplore_nash_m_int8_compile": "not_run",
            "final_hbm_validation": "not_run; regenerate thresholds from HBM validation predictions",
            "s100p_board_benchmark": "not_run",
            "qwen_concurrency_benchmark": "not_run",
            "target_vehicle_accuracy": "not_run",
            "deployment_eligible": False,
            "authorized_for_autonomous_cleaning": False,
            "motion_authorized": False,
        },
        "next_gate": (
            "On the actual board toolchain, compile this exact ONNX for nash-m INT8 using only the "
            "bound 40 train images; regenerate validation predictions and thresholds from the HBM; "
            "then run the A-E single-vision/map/planner/Qwen/thermal profile."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "sha256": sha256(output),
        "input_shape_nchw": manifest["input_shape_nchw"],
        "class_thresholds": manifest["postprocess"]["class_thresholds"],
        "qualification": manifest["qualification"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
