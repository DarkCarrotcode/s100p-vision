import json
from pathlib import Path

import pytest

from tools.compare_candidate_runtime_profiles import build_comparison
from tools.select_candidate_checkpoint import EXPECTED_CLASSES
from tools.select_candidate_thresholds import sha256


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_profile(tmp_path: Path, name: str, size: int, f1: float) -> Path:
    root = tmp_path / name
    root.mkdir()
    artifact_names = (
        "pytorch",
        "onnx",
        "dataset",
        "dataset_report",
        "equivalence_report",
        "onnx_validation_report",
        "onnx_threshold_report",
    )
    files = {key: root / f"{key}.json" for key in artifact_names}
    files["pytorch"].write_bytes(f"{name}-pt".encode())
    files["onnx"].write_bytes(f"{name}-onnx".encode())
    files["dataset"].write_bytes(b"shared-dataset")
    files["dataset_report"].write_bytes(b"shared-report")
    write_json(files["equivalence_report"], {"passed": True})
    write_json(
        files["onnx_validation_report"],
        {
            "schema": "sanitation-candidate-onnx-validation/1",
            "split": "val",
            "public_test_evaluated": False,
            "host_cpu_timing_ms": {
                "preprocess_mean": float(size / 100),
                "inference_mean": float(size / 20),
                "inference_p99": float(size / 18),
                "postprocess_mean": 1.0,
            },
        },
    )
    write_json(
        files["onnx_threshold_report"],
        {
            "schema": "sanitation-candidate-onnx-thresholds/1",
            "selection_split": "val",
            "public_test_evaluated": False,
            "pytorch_sha256": sha256(files["pytorch"]),
            "onnx_sha256": sha256(files["onnx"]),
            "dataset_yaml_sha256": sha256(files["dataset"]),
            "dataset_report_sha256": sha256(files["dataset_report"]),
            "validation_images": 46,
            "classes": {
                label: {
                    "threshold": 0.2,
                    "validation": {
                        "tp": 10,
                        "fp": 2,
                        "fn": 3,
                        "precision": 10 / 12,
                        "recall": 10 / 13,
                        "f1": f1,
                    },
                }
                for label in EXPECTED_CLASSES
            },
            "micro": {
                "tp": 40,
                "fp": 8,
                "fn": 12,
                "precision": 40 / 48,
                "recall": 40 / 52,
                "f1": f1,
            },
            "all_recall_constraints_met": True,
        },
    )
    artifacts = {
        key: {
            "path": str(path),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        for key, path in files.items()
    }
    profile = root / "profile.json"
    write_json(
        profile,
        {
            "schema": "sanitation-candidate-s100p-profile-handoff/1",
            "classes": list(EXPECTED_CLASSES),
            "public_test_evaluated_for_this_candidate": False,
            "input_shape_nchw": [1, 3, size, size],
            "preprocess": {"padding_rgb": [127, 127, 127]},
            "postprocess": {"decoder": "common", "nms_iou": 0.55},
            "artifacts": artifacts,
            "qualification": {
                "deployment_eligible": False,
                "authorized_for_autonomous_cleaning": False,
                "motion_authorized": False,
            },
        },
    )
    return profile


def test_comparison_accepts_same_sealed_validation_chain(tmp_path: Path) -> None:
    baseline = make_profile(tmp_path, "baseline", 640, 0.51)
    candidate = make_profile(tmp_path, "candidate", 960, 0.57)
    report = build_comparison(baseline, candidate)
    assert report["public_test_evaluated"] is False
    assert report["candidate_960_minus_baseline_640"]["f1"] == pytest.approx(0.06)
    assert report["board_profile_decision"]["retain_960_for_s100p_A_to_E"] is True
    assert report["qualification"]["motion_authorized"] is False


def test_comparison_rejects_opened_public_test(tmp_path: Path) -> None:
    baseline = make_profile(tmp_path, "baseline", 640, 0.51)
    candidate = make_profile(tmp_path, "candidate", 960, 0.57)
    profile = json.loads(candidate.read_text())
    threshold_path = Path(profile["artifacts"]["onnx_threshold_report"]["path"])
    thresholds = json.loads(threshold_path.read_text())
    thresholds["public_test_evaluated"] = True
    write_json(threshold_path, thresholds)
    profile["artifacts"]["onnx_threshold_report"]["sha256"] = sha256(threshold_path)
    profile["artifacts"]["onnx_threshold_report"]["bytes"] = threshold_path.stat().st_size
    write_json(candidate, profile)
    with pytest.raises(ValueError, match="validation-only"):
        build_comparison(baseline, candidate)


def test_comparison_rejects_dataset_mismatch(tmp_path: Path) -> None:
    baseline = make_profile(tmp_path, "baseline", 640, 0.51)
    candidate = make_profile(tmp_path, "candidate", 960, 0.57)
    profile = json.loads(candidate.read_text())
    dataset_path = Path(profile["artifacts"]["dataset"]["path"])
    dataset_path.write_bytes(b"different-dataset")
    profile["artifacts"]["dataset"]["sha256"] = sha256(dataset_path)
    profile["artifacts"]["dataset"]["bytes"] = dataset_path.stat().st_size
    threshold_path = Path(profile["artifacts"]["onnx_threshold_report"]["path"])
    thresholds = json.loads(threshold_path.read_text())
    thresholds["dataset_yaml_sha256"] = sha256(dataset_path)
    write_json(threshold_path, thresholds)
    profile["artifacts"]["onnx_threshold_report"]["sha256"] = sha256(threshold_path)
    profile["artifacts"]["onnx_threshold_report"]["bytes"] = threshold_path.stat().st_size
    write_json(candidate, profile)
    with pytest.raises(ValueError, match="not comparable"):
        build_comparison(baseline, candidate)
