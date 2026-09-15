from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path, schema: str | None = None) -> dict[str, Any]:
    path = path.resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    if schema is not None and value.get("schema") != schema:
        raise ValueError(f"{path.name} schema must be {schema}")
    return value


def metric_delta(validation: dict, test: dict, section: str, metric: str) -> float:
    return float(test[section][metric]) - float(validation[section][metric])


def build(
    family_path: Path,
    validation_path: Path,
    test_path: Path,
    archive_path: Path,
    stability_path: Path,
    export_path: Path,
    equivalence_path: Path,
    geometry_path: Path,
) -> dict[str, Any]:
    family = load(family_path, "lost-and-found-model-family-selection/1")
    validation = load(validation_path, "lost-and-found-candidate-evaluation/1")
    test = load(test_path, "lost-and-found-candidate-evaluation/1")
    archive = load(archive_path, "zip-archive-integrity/1")
    stability = load(stability_path, "lost-and-found-conversion-stability/1")
    export = load(export_path)
    equivalence = load(equivalence_path)
    geometry = load(geometry_path, "lost-and-found-resized-component-audit/1")

    if family.get("official_test_opened") is not False:
        raise ValueError("family selection was not frozen before official test")
    if validation.get("split") != "val" or validation.get("threshold_selected_on_this_split") is not True:
        raise ValueError("validation evidence is not a frozen validation report")
    if validation.get("official_test_evaluated") is not False:
        raise ValueError("validation rebind must explicitly precede official test evaluation")
    if validation.get("validation_evidence_method") != "content_identity_rebind_without_new_inference":
        raise ValueError("validation evidence is not the hash-stability rebind")
    if test.get("split") != "test" or test.get("threshold_selected_on_this_split") is not False:
        raise ValueError("test evidence is not a fixed-threshold official-test report")
    if test.get("frozen_validation_report_sha256") != sha256(validation_path.resolve()):
        raise ValueError("test is not bound to this frozen validation report")
    if test.get("model_sha256") != validation.get("model_sha256"):
        raise ValueError("validation/test model mismatch")
    if test.get("model_sha256") != family.get("selected_model_sha256"):
        raise ValueError("official test model differs from family selection")
    if test.get("conversion_report_sha256") != validation.get("conversion_report_sha256"):
        raise ValueError("validation/test conversion mismatch")
    threshold = float(family["selected_threshold"])
    if float(validation["selected"]["threshold"]) != threshold or float(test["selected"]["threshold"]) != threshold:
        raise ValueError("validation/test threshold differs from family selection")
    if archive.get("passed") is not True or archive.get("bad_member") is not None:
        raise ValueError("official image archive integrity did not pass")
    if stability.get("passed") is not True or stability.get("official_test_complete") is not True:
        raise ValueError("complete conversion stability did not pass")
    if stability["complete"]["sha256"] != test["conversion_report_sha256"]:
        raise ValueError("test conversion differs from stability evidence")
    if export.get("source_model_sha256") != test["model_sha256"]:
        raise ValueError("ONNX export differs from tested model")
    if equivalence.get("passed") is not True:
        raise ValueError("floating ONNX equivalence failed")
    if equivalence.get("pytorch_sha256") != test["model_sha256"]:
        raise ValueError("equivalence PyTorch model differs from tested model")
    if equivalence.get("onnx_sha256") != export.get("output_sha256"):
        raise ValueError("equivalence ONNX differs from export")
    if geometry.get("split") != "test" or geometry.get("images") != test.get("images"):
        raise ValueError("truth component geometry is not for this complete test split")
    if geometry.get("conversion_report_sha256") != test.get("conversion_report_sha256"):
        raise ValueError("truth component geometry conversion differs from official test")
    test_truth_components = int(test["selected"]["components_iou_0_25"]["counts"]["truth_components"])
    if int(geometry.get("resized_raster_components", -1)) != test_truth_components:
        raise ValueError("truth component geometry does not match evaluated test raster")
    for evidence in (validation, test):
        if any(evidence.get(key) is not False for key in (
            "commercial_training_or_deployment_eligible",
            "target_vehicle_deployment_eligible",
            "motion_authorized",
        )):
            raise ValueError("research evaluation eligibility must remain false")

    val = validation["selected"]
    tst = test["selected"]
    deltas = {
        "pixel": {metric: metric_delta(val, tst, "pixel", metric) for metric in ("precision", "recall", "f1", "iou")},
        "components_iou_0_25": {
            metric: metric_delta(val, tst, "components_iou_0_25", metric)
            for metric in ("precision", "recall", "f1")
        },
        "components_iou_0_50": {
            metric: metric_delta(val, tst, "components_iou_0_50", metric)
            for metric in ("precision", "recall", "f1")
        },
    }
    evidence_paths = {
        "family_selection": family_path,
        "frozen_validation": validation_path,
        "official_test": test_path,
        "image_archive_integrity": archive_path,
        "conversion_stability": stability_path,
        "floating_onnx_export": export_path,
        "floating_onnx_equivalence": equivalence_path,
        "test_truth_component_geometry": geometry_path,
    }
    return {
        "schema": "lost-and-found-road-hazard-final-evidence/1",
        "role": "non-commercial public-domain research evidence; not target-vehicle acceptance",
        "official_test_evaluated_once": True,
        "selection_preceded_official_test": True,
        "model": test["model"],
        "model_sha256": test["model_sha256"],
        "threshold": threshold,
        "input_shape": export["input_shape"],
        "floating_onnx": export["output"],
        "floating_onnx_sha256": export["output_sha256"],
        "dataset": {
            "validation_images": validation["images"],
            "validation_sequences": validation["sequences"],
            "official_test_images": test["images"],
            "official_test_sequences": test["sequences"],
            "source_crop_polygon_components": geometry["source_crop_components"],
            "evaluation_raster_components": geometry["resized_raster_components"],
            "component_topology_differing_images": geometry["differing_images"],
            "archive_sha256": archive["sha256"],
            "conversion_report_sha256": test["conversion_report_sha256"],
        },
        "validation": val,
        "official_test": tst,
        "test_minus_validation": deltas,
        "evidence": {
            name: {"path": str(path.resolve()), "sha256": sha256(path.resolve())}
            for name, path in evidence_paths.items()
        },
        "deployment_status": {
            "floating_split_head_onnx_equivalence": "passed",
            "openexplore_int8_compile": "not_run",
            "quantized_accuracy": "not_run",
            "s100p_latency_power": "not_run",
            "qwen_concurrency": "not_run",
            "target_vehicle_accuracy": "not_run",
        },
        "license_scope": "LostAndFound non-commercial research only; no data or derivative commercial use",
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bind the one-time LostAndFound test result to all frozen evidence")
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--stability", required=True, type=Path)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--equivalence", required=True, type=Path)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = build(
        args.family, args.validation, args.test, args.archive, args.stability,
        args.export, args.equivalence, args.geometry,
    )
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "model_sha256": report["model_sha256"],
        "threshold": report["threshold"],
        "official_test_images": report["dataset"]["official_test_images"],
        "official_test_component_f1_iou_0_25": report["official_test"]["components_iou_0_25"]["f1"],
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
