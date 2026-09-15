from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.evaluate_roadwork_obstacle_candidate import sha256_file


def _load(path: Path, schema: str | None = None) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    if schema is not None and value.get("schema") != schema:
        raise ValueError(f"{path.name} schema must be {schema}")
    return value


def build_operating_manifest(
    base_manifest_path: Path,
    operating_point_path: Path,
    smoke_report_path: Path,
    output: Path,
) -> dict:
    paths = [
        base_manifest_path.resolve(), operating_point_path.resolve(), smoke_report_path.resolve()
    ]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"required operating evidence is missing: {path}")
    base_manifest_path, operating_point_path, smoke_report_path = paths
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite operating manifest: {output}")

    base = _load(base_manifest_path, "roadwork-obstacle-s100p-candidate-manifest/1")
    operating = _load(
        operating_point_path, "roadwork-obstacle-operating-point-selection/1"
    )
    smoke = _load(smoke_report_path)
    if base.get("target_vehicle_deployment_eligible") is not False:
        raise ValueError("base manifest must not claim target-vehicle deployment eligibility")
    if base.get("motion_authorized") is not False:
        raise ValueError("base manifest must not authorize motion")
    if operating.get("target_vehicle_deployment_eligible") is not False:
        raise ValueError("operating-point report must not claim target deployment")
    if operating.get("motion_authorized") is not False:
        raise ValueError("operating-point report must not authorize motion")

    model = base.get("artifacts", {}).get("pytorch", {})
    onnx = base.get("artifacts", {}).get("floating_onnx", {})
    if operating.get("model_sha256") != model.get("sha256"):
        raise ValueError("operating-point report model differs from base manifest")
    if sha256_file(Path(smoke.get("model", ""))) != onnx.get("sha256"):
        raise ValueError("smoke report model differs from base manifest ONNX")
    balanced = operating.get("balanced_f1_profile", {})
    thresholds = balanced.get("class_thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != {
        "static_obstacle", "dynamic_obstacle"
    }:
        raise ValueError("balanced profile must contain both obstacle thresholds")
    smoke_thresholds = smoke.get("class_thresholds")
    if smoke_thresholds != thresholds:
        raise ValueError("smoke class thresholds differ from selected balanced profile")
    if smoke.get("task") != "segment" or len(smoke.get("output_shapes", [])) != 10:
        raise ValueError("smoke report must use the ten-output segmentation protocol")

    report = {
        "schema": "roadwork-obstacle-s100p-operating-manifest/1",
        "role": "ROADWork source-domain obstacle operating-point evidence only",
        "base_manifest": {
            "path": str(base_manifest_path),
            "sha256": sha256_file(base_manifest_path),
        },
        "model": model,
        "floating_onnx": onnx,
        "balanced_f1_profile": balanced,
        "recall_constrained_profile": operating.get("recall_constrained_profile"),
        "evidence": {
            "operating_point_selection": {
                "path": str(operating_point_path),
                "sha256": sha256_file(operating_point_path),
            },
            "balanced_threshold_float_onnx_smoke": {
                "path": str(smoke_report_path),
                "sha256": sha256_file(smoke_report_path),
                "rendered": smoke.get("rendered"),
                "rendered_sha256": sha256_file(Path(smoke["rendered"])),
            },
        },
        "limitations": [
            "Thresholds were selected on ROADWork source-domain validation with box IoU, not mask IoU.",
            "The validation split contains no reviewed empty-road negative frames.",
            "High-confidence building-facade false positives remain visible in the smoke image.",
            "No OpenExplore INT8, HBM, S100P, target-camera, or Qwen-concurrency evidence exists.",
        ],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bind ROADWork class thresholds and float ONNX smoke to a base candidate manifest"
    )
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--operating-point", required=True, type=Path)
    parser.add_argument("--smoke-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = build_operating_manifest(
        args.base_manifest, args.operating_point, args.smoke_report, args.output
    )
    print(json.dumps({
        "class_thresholds": report["balanced_f1_profile"]["class_thresholds"],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
