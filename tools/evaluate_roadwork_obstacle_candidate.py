from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED_NAMES = {0: "static_obstacle", 1: "dynamic_obstacle"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric_payload(metric, class_index: int) -> dict:
    precision, recall, map50, map50_95 = metric.class_result(class_index)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "map50": float(map50),
        "map50_95": float(map50_95),
    }


def validate_candidate_contract(dataset_yaml: Path) -> tuple[Path, dict]:
    dataset_yaml = dataset_yaml.resolve()
    conversion_report = dataset_yaml.parent / "conversion_report.json"
    if not conversion_report.is_file():
        raise ValueError(f"missing ROADWork conversion report: {conversion_report}")
    report = json.loads(conversion_report.read_text(encoding="utf-8"))
    if report.get("schema") != "roadwork-obstacle-yolo-dataset/1":
        raise ValueError("dataset is not an audited ROADWork obstacle conversion")
    if report.get("classes") != ["static_obstacle", "dynamic_obstacle"]:
        raise ValueError("ROADWork dataset class contract differs from the two-role evaluator")
    cross_split = report.get("cross_split", {})
    if cross_split.get("image_sha256_overlap") != 0:
        raise ValueError("ROADWork conversion has image content leakage")
    if cross_split.get("source_group_overlap") != 0:
        raise ValueError("ROADWork conversion has source-group leakage")
    if not report.get("candidate_training_eligible"):
        raise ValueError("ROADWork conversion is not structurally eligible even for candidate training")
    if report.get("target_vehicle_deployment_eligible") is not False:
        raise ValueError("public ROADWork conversion must not claim target-vehicle deployment eligibility")
    if report.get("motion_authorized") is not False:
        raise ValueError("public ROADWork conversion must never authorize motion")
    return conversion_report, report


def evaluate(
    model_path: Path,
    dataset_yaml: Path,
    output: Path,
    *,
    image_size: int = 640,
    batch: int = 8,
    device: str = "0",
    confidence: float = 0.001,
    nms_iou: float = 0.6,
    max_det: int = 1000,
) -> dict:
    from ultralytics import YOLO

    model_path = model_path.resolve()
    dataset_yaml = dataset_yaml.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty evaluation output: {output}")
    conversion_report, conversion = validate_candidate_contract(dataset_yaml)
    model = YOLO(str(model_path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != EXPECTED_NAMES:
        raise ValueError(f"model class contract must be {EXPECTED_NAMES}, got {names}")
    metrics = model.val(
        data=str(dataset_yaml),
        split="val",
        imgsz=image_size,
        batch=batch,
        device=device,
        workers=0,
        conf=confidence,
        iou=nms_iou,
        max_det=max_det,
        plots=True,
        project=str(output.parent),
        name=output.name,
        exist_ok=False,
        verbose=True,
    )
    if list(metrics.box.ap_class_index) != [0, 1]:
        raise ValueError(
            f"evaluation did not return both expected classes: {metrics.box.ap_class_index}"
        )
    classes = {}
    for class_index, name in EXPECTED_NAMES.items():
        classes[name] = {
            "box": _metric_payload(metrics.box, class_index),
            "mask": _metric_payload(metrics.seg, class_index),
        }
    report = {
        "schema": "roadwork-obstacle-candidate-evaluation/1",
        "model": str(model_path),
        "model_sha256": sha256_file(model_path),
        "dataset_yaml": str(dataset_yaml),
        "dataset_yaml_sha256": sha256_file(dataset_yaml),
        "conversion_report": str(conversion_report),
        "conversion_report_sha256": sha256_file(conversion_report),
        "validation_images": int(conversion["splits"]["val"]["images"]),
        "validation_source_groups": len({
            record["source_group"] for record in conversion["splits"]["val"]["records"]
        }),
        "parameters": {
            "image_size": image_size,
            "batch": batch,
            "device": device,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "max_detections": max_det,
        },
        "aggregate": {
            key: float(value) for key, value in metrics.results_dict.items()
        },
        "classes": classes,
        "speed_ms_per_image": {
            key: float(value) for key, value in metrics.speed.items()
        },
        "scope": (
            "Public ROADWork source-domain diagnostic. A deliberately class/size/group-diverse "
            "small subset is not representative prevalence, is not a threshold-selection set, "
            "and cannot establish target-sweeper accuracy."
        ),
        "threshold_selection_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidate_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a two-role obstacle model on audited ROADWork data")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--max-det", type=int, default=1000)
    args = parser.parse_args()
    report = evaluate(
        args.model,
        args.dataset,
        args.output,
        image_size=args.image_size,
        batch=args.batch,
        device=args.device,
        confidence=args.confidence,
        nms_iou=args.iou,
        max_det=args.max_det,
    )
    print(json.dumps({
        "model_sha256": report["model_sha256"],
        "validation_images": report["validation_images"],
        "classes": report["classes"],
        "aggregate": report["aggregate"],
        "speed_ms_per_image": report["speed_ms_per_image"],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
