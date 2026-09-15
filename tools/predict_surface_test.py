from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from sanitation_vision.surface_inference import S100PHbmTraversableSurfaceModel
from tools.predict_surface_validation import _contract_sha256, select_surface_split_frames
from tools.prepare_vehicle_video import sha256_file
from tools.select_surface_threshold import EVIDENCE_SCHEMA


SCHEMA = "sanitation-traversable-surface-test-predictions/1"


def _validate_frozen_evidence(
    evidence: dict[str, Any],
    capture: dict[str, Any],
    capture_path: Path,
    split_path: Path,
    model: Any,
) -> tuple[float, dict[str, Any]]:
    if (
        evidence.get("schema") != EVIDENCE_SCHEMA
        or evidence.get("evidence_scope") != "target_vehicle"
        or evidence.get("qualified") is not True
    ):
        raise ValueError("surface test requires qualified target-vehicle validation evidence")
    if evidence.get("dataset_fingerprint_sha256") != capture.get(
        "dataset_fingerprint_sha256"
    ):
        raise ValueError("surface evidence fingerprint differs from capture")
    if evidence.get("inputs_sha256", {}).get("capture_manifest") != sha256_file(
        capture_path
    ) or evidence.get("inputs_sha256", {}).get("group_splits") != sha256_file(
        split_path
    ):
        raise ValueError("surface evidence inputs differ from current capture/splits")
    threshold = evidence.get("frozen_threshold")
    metrics = evidence.get("metrics")
    constraints = evidence.get("constraints_met")
    requirements = evidence.get("requirements")
    if not (
        isinstance(threshold, (int, float))
        and 0.0 < float(threshold) < 1.0
        and isinstance(metrics, dict)
        and isinstance(metrics.get("threshold"), (int, float))
        and math.isclose(
            float(metrics.get("threshold", float("nan"))),
            float(threshold),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and constraints
        == {"traversable_iou": True, "nontraversable_recall": True}
        and isinstance(requirements, dict)
        and isinstance(metrics.get("iou"), (int, float))
        and isinstance(metrics.get("nontraversable_recall"), (int, float))
        and isinstance(requirements.get("minimum_traversable_iou"), (int, float))
        and isinstance(requirements.get("minimum_nontraversable_recall"), (int, float))
        and math.isfinite(float(metrics["iou"]))
        and math.isfinite(float(metrics["nontraversable_recall"]))
        and float(metrics["iou"]) >= float(requirements["minimum_traversable_iou"])
        and float(metrics["nontraversable_recall"])
        >= float(requirements["minimum_nontraversable_recall"])
    ):
        raise ValueError("surface evidence has an invalid frozen threshold or gates")
    provenance = evidence.get("model_provenance")
    if not isinstance(provenance, dict) or provenance.get("runtime_backend") != "s100p-hbm":
        raise ValueError("surface evidence lacks final S100P HBM provenance")
    model_path = Path(model.model_path).resolve()
    contract = model.runtime_contract()
    if not (
        model_path.is_file()
        and sha256_file(model_path) == model.model_sha256
        and provenance.get("sha256") == model.model_sha256
        and Path(str(provenance.get("path", ""))).resolve() == model_path
        and provenance.get("runtime_contract") == contract
        and provenance.get("runtime_contract_sha256") == _contract_sha256(contract)
    ):
        raise ValueError("surface test HBM differs from validation-frozen provenance")
    return float(threshold), provenance


def run_test_predictions(
    capture_path: Path,
    split_path: Path,
    evidence_path: Path,
    model: Any,
    output: Path,
) -> dict[str, Any]:
    capture_path = capture_path.resolve()
    split_path = split_path.resolve()
    evidence_path = evidence_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite surface test output: {output}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if capture.get("schema") != "sanitation-target-capture/1":
        raise ValueError("unsupported target capture schema")
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    threshold, provenance = _validate_frozen_evidence(
        evidence, capture, capture_path, split_path, model
    )
    frames = select_surface_split_frames(
        capture, splits, capture_path.parent, split="test"
    )
    probability_dir = output / "probability_u16"
    probability_dir.mkdir(parents=True)
    rows = []
    for index, frame in enumerate(frames):
        prediction = model.predict(str(frame["resolved_path"]))
        probability = np.asarray(prediction.probability, dtype=np.float32)
        expected_shape = (int(frame["height"]), int(frame["width"]))
        if (
            probability.shape != expected_shape
            or not np.all(np.isfinite(probability))
            or np.any((probability < 0.0) | (probability > 1.0))
        ):
            raise ValueError(f"invalid test surface probability: {frame['image_id']}")
        encoded = np.rint(probability * 65535.0).astype(np.uint16)
        sidecar = probability_dir / f"{index:06d}.npz"
        np.savez_compressed(sidecar, probability_u16=encoded)
        rows.append({
            "image_id": str(frame["image_id"]),
            "capture_group": str(frame["capture_group"]),
            "image": str(frame["resolved_path"]),
            "image_sha256": str(frame["sha256"]),
            "width": int(frame["width"]),
            "height": int(frame["height"]),
            "probability": {
                "path": sidecar.relative_to(output).as_posix(),
                "sha256": sha256_file(sidecar),
                "array": "probability_u16",
                "dtype": "uint16",
                "shape": list(encoded.shape),
                "decode": "float32(probability_u16)/65535",
            },
        })
    report = {
        "schema": SCHEMA,
        "evidence_scope": "target_vehicle_frozen_test_inference",
        "split": "test",
        "ground_truth_read_during_inference": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "capture_dataset_fingerprint_sha256": capture.get(
            "dataset_fingerprint_sha256"
        ),
        "test_frames": len(rows),
        "frozen_threshold": threshold,
        "model_provenance": provenance,
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path),
            "group_splits": sha256_file(split_path),
            "validation_evidence": sha256_file(evidence_path),
        },
        "images": rows,
        "policy": (
            "Model-only inference on frozen test groups using the validation-frozen HBM. "
            "No test surface truth is read by this process."
        ),
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run validation-frozen S100P surface HBM on sealed target test frames"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--validation-evidence", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evidence = json.loads(
        Path(args.validation_evidence).resolve().read_text(encoding="utf-8")
    )
    threshold = evidence.get("frozen_threshold")
    if not isinstance(threshold, (int, float)):
        raise SystemExit("validation evidence has no numeric frozen_threshold")
    model = S100PHbmTraversableSurfaceModel(args.model, threshold=float(threshold))
    report = run_test_predictions(
        Path(args.capture_manifest),
        Path(args.group_splits),
        Path(args.validation_evidence),
        model,
        Path(args.output),
    )
    report_path = Path(args.output).resolve() / "report.json"
    print(json.dumps({
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "test_frames": report["test_frames"],
        "frozen_threshold": report["frozen_threshold"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
