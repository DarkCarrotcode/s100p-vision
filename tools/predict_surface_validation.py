from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from sanitation_vision.surface_inference import S100PHbmTraversableSurfaceModel
from tools.prepare_vehicle_video import sha256_file


SCHEMA = "sanitation-traversable-surface-validation-predictions/1"


def _contract_sha256(contract: dict) -> str:
    encoded = json.dumps(
        contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_surface_split_frames(
    capture: dict[str, Any],
    group_splits: dict[str, str],
    root: Path,
    *,
    split: str,
) -> list[dict[str, Any]]:
    if split not in {"val", "test"}:
        raise ValueError("surface inference split must be val or test")
    rows = capture.get("frames")
    if not isinstance(rows, list):
        raise ValueError("capture frames must be a list")
    groups = {str(frame.get("capture_group")) for frame in rows}
    missing = sorted(groups - set(group_splits))
    if missing:
        raise ValueError(f"capture groups have no split assignment: {missing}")
    if any(value not in {"train", "val", "test"} for value in group_splits.values()):
        raise ValueError("group split values must be train, val or test")
    selected = []
    seen_ids: set[str] = set()
    for frame in rows:
        image_id = str(frame.get("image_id", ""))
        if not image_id or image_id in seen_ids:
            raise ValueError(f"capture image_id is empty or duplicated: {image_id}")
        seen_ids.add(image_id)
        if group_splits[str(frame["capture_group"])] != split:
            continue
        image_path = (root / str(frame.get("image", ""))).resolve()
        if not image_path.is_file() or sha256_file(image_path) != frame.get("sha256"):
            raise ValueError(f"{split} image is missing or changed: {image_id}")
        selected.append({**frame, "resolved_path": image_path})
    if not selected:
        raise ValueError(f"group split file contains no {split} frames")
    return selected


def run_predictions(
    capture_path: Path,
    split_path: Path,
    model: Any,
    output: Path,
) -> dict:
    capture_path = capture_path.resolve()
    split_path = split_path.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite surface validation output: {output}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if capture.get("schema") != "sanitation-target-capture/1":
        raise ValueError("unsupported target capture schema")
    group_splits = json.loads(split_path.read_text(encoding="utf-8"))
    frames = select_surface_split_frames(
        capture, group_splits, capture_path.parent, split="val"
    )
    if getattr(model, "runtime_backend", None) != "s100p-hbm":
        raise ValueError("target surface validation must run the final S100P HBM")
    model_path = Path(model.model_path).resolve()
    if not model_path.is_file() or sha256_file(model_path) != model.model_sha256:
        raise ValueError("surface HBM file is missing or changed")
    contract = model.runtime_contract()
    if contract.get("schema") != "sanitation-s100p-hbm-runtime-contract/1":
        raise ValueError("surface HBM runtime contract schema is invalid")
    contract_sha256 = _contract_sha256(contract)

    probability_dir = output / "probability_u16"
    probability_dir.mkdir(parents=True)
    rows = []
    for index, frame in enumerate(frames):
        prediction = model.predict(str(frame["resolved_path"]))
        probability = np.asarray(prediction.probability, dtype=np.float32)
        expected_shape = (int(frame["height"]), int(frame["width"]))
        if probability.shape != expected_shape or not np.all(np.isfinite(probability)):
            raise ValueError(
                f"invalid surface probability for {frame['image_id']}: {probability.shape}"
            )
        if np.any((probability < 0.0) | (probability > 1.0)):
            raise ValueError(f"surface probability is outside [0,1]: {frame['image_id']}")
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
        "evidence_scope": "target_vehicle_validation_inference",
        "split": "val",
        "ground_truth_read_during_inference": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "capture_dataset_fingerprint_sha256": capture.get(
            "dataset_fingerprint_sha256"
        ),
        "validation_frames": len(rows),
        "model_provenance": {
            "path": str(model_path),
            "sha256": model.model_sha256,
            "runtime_backend": "s100p-hbm",
            "model_protocol": "semantic-logits",
            "runtime_contract": contract,
            "runtime_contract_sha256": contract_sha256,
        },
        "inputs_sha256": {
            "capture_manifest": sha256_file(capture_path),
            "group_splits": sha256_file(split_path),
        },
        "images": rows,
        "policy": (
            "Model-only inference on validation groups. No surface truth or frozen test "
            "frames are read; threshold selection consumes only these hash-bound sidecars."
        ),
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run final S100P surface HBM on target validation frames without reading truth"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # The threshold is deliberately a neutral decode value: probability output
    # is threshold-independent and the HBM runtime contract excludes thresholds.
    model = S100PHbmTraversableSurfaceModel(args.model, threshold=0.5)
    report = run_predictions(
        Path(args.capture_manifest), Path(args.group_splits), model, Path(args.output)
    )
    report_path = Path(args.output).resolve() / "report.json"
    print(json.dumps({
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "validation_frames": report["validation_frames"],
        "model_provenance": report["model_provenance"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
