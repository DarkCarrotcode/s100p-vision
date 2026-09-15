from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


S100P_DEPLOYMENT_SCHEMA = "sanitation-s100p-deployment-manifest/1"
S100P_VISION_ROLES = {
    "litter_search", "leaf_coverage", "obstacle_semantic", "traversable_surface"
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def validated_hbm_model(
    role: str,
    record: Any,
    base: Path,
    *,
    verify_file: bool = True,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"deployment model provenance is invalid: {role}")
    contract = record.get("runtime_contract")
    contract_sha = record.get("runtime_contract_sha256")
    if not (
        record.get("runtime_backend") == "s100p-hbm"
        and is_sha256(record.get("sha256"))
        and isinstance(record.get("model_protocol"), str)
        and bool(record["model_protocol"])
        and isinstance(contract, dict)
        and contract.get("schema") == "sanitation-s100p-hbm-runtime-contract/1"
        and contract_sha == canonical_sha256(contract)
    ):
        raise ValueError(f"deployment HBM contract is invalid: {role}")
    raw_path = record.get("path", record.get("locator"))
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"deployment HBM path is missing: {role}")
    model_path = Path(raw_path)
    if not model_path.is_absolute():
        model_path = base / model_path
    model_path = model_path.resolve()
    if verify_file and (
        not model_path.is_file() or sha256_file(model_path) != record["sha256"].lower()
    ):
        raise ValueError(f"deployment HBM is missing or changed: {role}")
    return {
        "role": role,
        "path": str(model_path),
        "sha256": record["sha256"].lower(),
        "runtime_backend": "s100p-hbm",
        "model_protocol": record["model_protocol"],
        "runtime_contract": contract,
        "runtime_contract_sha256": contract_sha,
    }


def validate_s100p_deployment_manifest(
    payload: Any,
    *,
    manifest_path: Path,
    verify_files: bool = True,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == S100P_DEPLOYMENT_SCHEMA
        and payload.get("evidence_scope") == "target_vehicle"
        and isinstance(payload.get("board"), dict)
        and payload["board"].get("model") == "RDK S100P"
    ):
        raise ValueError("unsupported or non-target S100P deployment manifest")
    board = payload["board"]
    if any(
        not isinstance(board.get(name), str) or not board[name].strip()
        for name in (
            "serial", "rdk_os_version", "openexplore_version",
            "hbm_runtime_version",
        )
    ):
        raise ValueError("S100P deployment manifest lacks board/runtime identity")
    models = payload.get("vision_models")
    if not isinstance(models, dict) or set(models) != S100P_VISION_ROLES:
        raise ValueError("S100P deployment manifest must contain exactly four vision models")
    normalized_models = {
        role: validated_hbm_model(
            role, record, manifest_path.parent, verify_file=verify_files
        )
        for role, record in models.items()
    }
    qwen = payload.get("qwen_model")
    if not isinstance(qwen, dict) or any(
        not isinstance(qwen.get(name), str) or not qwen[name].strip()
        for name in ("name", "path", "sha256", "quantization", "runtime")
    ) or not isinstance(qwen.get("context_length"), int) or isinstance(
        qwen.get("context_length"), bool
    ) or qwen["context_length"] <= 0:
        raise ValueError("S100P deployment manifest lacks exact Qwen model identity")
    if not is_sha256(qwen["sha256"]):
        raise ValueError("Qwen model SHA-256 is invalid")
    qwen_path = Path(qwen["path"])
    if not qwen_path.is_absolute():
        qwen_path = manifest_path.parent / qwen_path
    qwen_path = qwen_path.resolve()
    if verify_files and (
        not qwen_path.is_file() or sha256_file(qwen_path) != qwen["sha256"].lower()
    ):
        raise ValueError("Qwen model artifact is missing or changed")
    identity_payload = {key: value for key, value in payload.items() if key != "manifest_id"}
    expected_id = canonical_sha256(identity_payload)
    if payload.get("manifest_id") != expected_id:
        raise ValueError("S100P deployment manifest_id is invalid")
    return {
        **payload,
        "vision_models": normalized_models,
        "qwen_model": {
            **qwen,
            "path": str(qwen_path),
            "sha256": qwen["sha256"].lower(),
        },
    }
