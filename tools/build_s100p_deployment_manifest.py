from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from sanitation_vision.deployment_evidence import (
    S100P_DEPLOYMENT_SCHEMA as SCHEMA,
    S100P_VISION_ROLES as VISION_ROLES,
    canonical_sha256 as _canonical_sha256,
    is_sha256 as _is_sha256,
    validate_s100p_deployment_manifest as validate_deployment_manifest,
    validated_hbm_model as _validated_model,
)
from tools.prepare_vehicle_video import sha256_file


def build_manifest(
    thresholds_path: Path,
    perception_acceptance_path: Path,
    surface_test_path: Path,
    qwen_model_path: Path,
    output_path: Path,
    *,
    board_serial: str,
    rdk_os_version: str,
    openexplore_version: str,
    hbm_runtime_version: str,
    qwen_name: str,
    qwen_quantization: str,
    qwen_context_length: int,
    qwen_runtime: str,
) -> dict[str, Any]:
    thresholds_path, perception_acceptance_path, surface_test_path, qwen_model_path = [
        path.resolve() for path in (
            thresholds_path, perception_acceptance_path, surface_test_path, qwen_model_path
        )
    ]
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite S100P deployment manifest: {output_path}")
    required_strings = {
        "board_serial": board_serial,
        "rdk_os_version": rdk_os_version,
        "openexplore_version": openexplore_version,
        "hbm_runtime_version": hbm_runtime_version,
        "qwen_name": qwen_name,
        "qwen_quantization": qwen_quantization,
        "qwen_runtime": qwen_runtime,
    }
    if any(not isinstance(value, str) or not value.strip() for value in required_strings.values()):
        raise ValueError("deployment board/Qwen identity fields must be nonempty")
    if qwen_context_length <= 0:
        raise ValueError("qwen_context_length must be positive")
    if not qwen_model_path.is_file():
        raise FileNotFoundError(qwen_model_path)
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    perception = json.loads(perception_acceptance_path.read_text(encoding="utf-8"))
    surface = json.loads(surface_test_path.read_text(encoding="utf-8"))
    if not (
        thresholds.get("schema") == "sanitation-frozen-thresholds/1"
        and thresholds.get("selection_split") == "val"
        and isinstance(thresholds.get("model_provenance"), dict)
    ):
        raise ValueError("deployment requires validation-frozen perception thresholds")
    if not (
        perception.get("schema") == "sanitation-target-vehicle-acceptance/2"
        and perception.get("profile") == "acceptance"
        and perception.get("evidence_scope") == "target_vehicle"
        and perception.get("passed") is True
        and perception.get("provenance", {}).get("valid") is True
        and perception.get("provenance", {}).get("thresholds_sha256")
        == sha256_file(thresholds_path)
        and perception.get("provenance", {}).get("model_provenance")
        == thresholds["model_provenance"]
    ):
        raise ValueError("deployment requires matching passed perception test acceptance")
    if not (
        surface.get("schema") == "sanitation-traversable-surface-test-evaluation/1"
        and surface.get("evidence_scope") == "target_vehicle"
        and surface.get("qualified") is True
        and isinstance(surface.get("model_provenance"), dict)
    ):
        raise ValueError("deployment requires qualified surface frozen-test evidence")
    fingerprint = thresholds.get("dataset_fingerprint_sha256")
    if (
        not _is_sha256(fingerprint)
        or perception.get("dataset_fingerprint_sha256") != fingerprint
        or surface.get("dataset_fingerprint_sha256") != fingerprint
    ):
        raise ValueError("deployment evidence dataset fingerprints differ")
    threshold_models = thresholds["model_provenance"]
    if set(threshold_models) != VISION_ROLES - {"traversable_surface"}:
        raise ValueError("perception thresholds lack exactly three model roles")
    vision_models = {
        role: _validated_model(role, record, thresholds_path.parent)
        for role, record in threshold_models.items()
    }
    vision_models["traversable_surface"] = _validated_model(
        "traversable_surface", surface["model_provenance"], surface_test_path.parent
    )
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "evidence_scope": "target_vehicle",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint_sha256": fingerprint,
        "board": {
            "model": "RDK S100P",
            "serial": board_serial.strip(),
            "rdk_os_version": rdk_os_version.strip(),
            "openexplore_version": openexplore_version.strip(),
            "hbm_runtime_version": hbm_runtime_version.strip(),
        },
        "vision_models": vision_models,
        "qwen_model": {
            "name": qwen_name.strip(),
            "path": str(qwen_model_path),
            "sha256": sha256_file(qwen_model_path),
            "quantization": qwen_quantization.strip(),
            "context_length": qwen_context_length,
            "runtime": qwen_runtime.strip(),
        },
        "inputs_sha256": {
            "thresholds": sha256_file(thresholds_path),
            "perception_acceptance": sha256_file(perception_acceptance_path),
            "surface_test_evaluation": sha256_file(surface_test_path),
        },
        "policy": (
            "Every A-E event must contain this file's SHA-256 as "
            "deployment_manifest_sha256. Changing any HBM, runtime contract, board "
            "runtime, or Qwen artifact requires a new manifest and a complete rerun."
        ),
    }
    payload["manifest_id"] = _canonical_sha256(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seal the exact S100P vision/Qwen deployment used by A-E acceptance"
    )
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--perception-acceptance", required=True)
    parser.add_argument("--surface-test-evaluation", required=True)
    parser.add_argument("--qwen-model", required=True)
    parser.add_argument("--qwen-name", required=True)
    parser.add_argument("--qwen-quantization", required=True)
    parser.add_argument("--qwen-context-length", required=True, type=int)
    parser.add_argument("--qwen-runtime", required=True)
    parser.add_argument("--board-serial", required=True)
    parser.add_argument("--rdk-os-version", required=True)
    parser.add_argument("--openexplore-version", required=True)
    parser.add_argument("--hbm-runtime-version", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = build_manifest(
        Path(args.thresholds), Path(args.perception_acceptance),
        Path(args.surface_test_evaluation), Path(args.qwen_model), Path(args.output),
        board_serial=args.board_serial,
        rdk_os_version=args.rdk_os_version,
        openexplore_version=args.openexplore_version,
        hbm_runtime_version=args.hbm_runtime_version,
        qwen_name=args.qwen_name,
        qwen_quantization=args.qwen_quantization,
        qwen_context_length=args.qwen_context_length,
        qwen_runtime=args.qwen_runtime,
    )
    output = Path(args.output).resolve()
    print(json.dumps({
        "output": str(output),
        "output_sha256": sha256_file(output),
        "manifest_id": result["manifest_id"],
        "vision_models": sorted(result["vision_models"]),
        "qwen_model": result["qwen_model"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
