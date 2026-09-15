from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from sanitation_vision.detectors import (
    OnnxLeafCoverageDetector,
    S100PHbmDetector,
    S100PHbmLeafCoverageDetector,
    UltralyticsDetector,
)
from tools.prepare_vehicle_video import sha256_file


SUPPORTED_RUNTIME_BACKENDS = ("ultralytics", "s100p-hbm")
SUPPORTED_LEAF_MODEL_PROTOCOLS = ("yolo-seg", "semantic-logits")


def build_vehicle_detectors(
    specs: list[tuple[str, Path, float, int]],
    *,
    runtime_backend: str,
    nms_iou: float,
    image_size: int,
    leaf_model_protocol: str = "yolo-seg",
) -> dict[str, Any]:
    """Build the three role-specific detectors with one auditable runtime choice."""
    if runtime_backend not in SUPPORTED_RUNTIME_BACKENDS:
        raise ValueError(f"unsupported runtime backend: {runtime_backend}")
    if leaf_model_protocol not in SUPPORTED_LEAF_MODEL_PROTOCOLS:
        raise ValueError(f"unsupported leaf model protocol: {leaf_model_protocol}")
    detectors: dict[str, Any] = {}
    for role, path, inference_floor, max_detections in specs:
        if runtime_backend == "s100p-hbm":
            if role == "litter_search":
                class_names = ("litter",)
                segmentation = False
            elif role == "leaf_coverage":
                if leaf_model_protocol == "semantic-logits":
                    detectors[role] = S100PHbmLeafCoverageDetector(
                        str(path),
                        confidence=inference_floor,
                        max_detections=max_detections,
                    )
                    continue
                class_names = ("leaf",)
                segmentation = True
            elif role == "obstacle_semantic":
                class_names = ("static_obstacle", "dynamic_obstacle")
                segmentation = True
            else:
                raise ValueError(f"unsupported vehicle model role: {role}")
            detectors[role] = S100PHbmDetector(
                str(path),
                class_names=class_names,
                confidence=inference_floor,
                iou=nms_iou,
                segmentation=segmentation,
                max_detections=max_detections,
            )
        elif role == "leaf_coverage" and leaf_model_protocol == "semantic-logits":
            detectors[role] = OnnxLeafCoverageDetector(
                str(path),
                confidence=inference_floor,
                max_detections=max_detections,
            )
        else:
            detectors[role] = UltralyticsDetector(
                str(path),
                confidence=inference_floor,
                iou=nms_iou,
                image_size=image_size,
                max_detections=max_detections,
            )
    return detectors


def vehicle_model_provenance(
    specs: list[tuple[str, Path, float, int]],
    *,
    runtime_backend: str,
    detectors: dict[str, Any] | None = None,
    leaf_model_protocol: str = "yolo-seg",
) -> dict[str, dict[str, Any]]:
    if leaf_model_protocol not in SUPPORTED_LEAF_MODEL_PROTOCOLS:
        raise ValueError(f"unsupported leaf model protocol: {leaf_model_protocol}")
    protocols = {
        "litter_search": "yolo-detect",
        "leaf_coverage": leaf_model_protocol,
        "obstacle_semantic": "yolo-seg",
    }
    provenance = {
        role: {
            "path": str(path),
            "sha256": sha256_file(path),
            "runtime_backend": runtime_backend,
            "artifact_format": path.suffix.lower().lstrip("."),
            "inference_floor": inference_floor,
            "max_detections": max_detections,
            "model_protocol": protocols.get(role, "unknown"),
        }
        for role, path, inference_floor, max_detections in specs
    }
    if detectors is not None:
        if set(detectors) != {role for role, _, _, _ in specs}:
            raise ValueError("detector roles do not match model provenance roles")
        for role, detector in detectors.items():
            runtime_contract = getattr(detector, "runtime_contract", None)
            if runtime_backend == "s100p-hbm" and not callable(runtime_contract):
                raise ValueError(f"HBM detector lacks a runtime contract: {role}")
            if callable(runtime_contract):
                contract = runtime_contract()
                serialized = json.dumps(
                    contract,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                provenance[role]["runtime_contract"] = contract
                provenance[role]["runtime_contract_sha256"] = hashlib.sha256(
                    serialized
                ).hexdigest()
    return provenance


def assert_frozen_models_match(
    threshold_payload: dict[str, Any],
    current_provenance: dict[str, dict[str, Any]],
    *,
    require_runtime_contract: bool = False,
) -> None:
    frozen = threshold_payload.get("model_provenance")
    if not isinstance(frozen, dict) or set(frozen) != set(current_provenance):
        raise ValueError("threshold file lacks complete frozen model provenance")
    for role, current in current_provenance.items():
        expected = frozen.get(role)
        if not isinstance(expected, dict) or expected.get("sha256") != current["sha256"]:
            raise ValueError(f"model does not match validation-frozen threshold provenance: {role}")
        frozen_backend = expected.get("runtime_backend")
        if frozen_backend != current["runtime_backend"]:
            raise ValueError(f"runtime backend does not match frozen threshold provenance: {role}")
        if expected.get("model_protocol") != current.get("model_protocol"):
            raise ValueError(f"model protocol does not match frozen threshold provenance: {role}")
        frozen_contract = expected.get("runtime_contract_sha256")
        current_contract = current.get("runtime_contract_sha256")
        if require_runtime_contract and (
            not isinstance(frozen_contract, str)
            or len(frozen_contract) != 64
            or not isinstance(current_contract, str)
            or len(current_contract) != 64
        ):
            raise ValueError(f"model lacks a complete HBM runtime contract: {role}")
        if frozen_contract is not None and current_contract is not None:
            if frozen_contract != current_contract:
                raise ValueError(
                    f"HBM runtime contract does not match validation provenance: {role}"
                )
