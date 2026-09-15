from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from sanitation_vision.detectors import UltralyticsDetector

from tools.select_detection_threshold import evaluate_threshold, predict, read_ground_truth


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def domain_input_lock(root: Path) -> dict[str, str | None]:
    dataset_yaml = root / "dataset.yaml"
    return {
        "root": str(root),
        "dataset_yaml": str(dataset_yaml) if dataset_yaml.is_file() else None,
        "dataset_yaml_sha256": file_sha256(dataset_yaml) if dataset_yaml.is_file() else None,
    }


def parse_domains(values: Iterable[str]) -> dict[str, Path]:
    domains: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --domain {value!r}; expected NAME=DATASET_ROOT")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name or name in domains:
            raise ValueError(f"Domain names must be non-empty and unique: {name!r}")
        domains[name] = Path(raw_path).resolve()
    if len(domains) < 2:
        raise ValueError("At least two --domain NAME=DATASET_ROOT arguments are required")
    return domains


def score_threshold(domain_metrics: dict[str, dict]) -> dict[str, float]:
    f1_values = [float(metrics["f1"]) for metrics in domain_metrics.values()]
    recall_values = [float(metrics["recall"]) for metrics in domain_metrics.values()]
    precision_values = [float(metrics["precision"]) for metrics in domain_metrics.values()]
    harmonic_f1 = (
        len(f1_values) / sum(1.0 / max(value, 1e-12) for value in f1_values)
        if f1_values else 0.0
    )
    return {
        "minimum_f1": min(f1_values),
        "harmonic_f1": harmonic_f1,
        "macro_f1": sum(f1_values) / len(f1_values),
        "minimum_recall": min(recall_values),
        "minimum_precision": min(precision_values),
    }


def select_threshold(curve: list[dict], target_recall: float) -> tuple[dict, str]:
    eligible = [row for row in curve if row["aggregate"]["minimum_recall"] >= target_recall]
    candidates = eligible or curve
    if not candidates:
        raise ValueError("Threshold curve is empty")
    selected = max(
        candidates,
        key=lambda row: (
            row["aggregate"]["minimum_f1"],
            row["aggregate"]["harmonic_f1"],
            row["aggregate"]["macro_f1"],
            row["aggregate"]["minimum_precision"],
            row["confidence"],
        ),
    )
    if eligible:
        rule = (
            "maximize worst-domain validation F1 among thresholds whose recall is at least "
            f"{target_recall:.2f} in every domain"
        )
    else:
        rule = (
            "maximize worst-domain validation F1 because no threshold attained the requested "
            f"{target_recall:.2f} recall in every domain"
        )
    return selected, rule


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze one detector confidence threshold without sacrificing a validation domain"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--domain", action="append", required=True, help="NAME=DATASET_ROOT; repeat")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    parser.add_argument("--min-confidence", type=float, default=0.01)
    parser.add_argument("--target-recall", type=float, default=0.50)
    parser.add_argument("--threshold-start", type=int, default=1)
    parser.add_argument("--threshold-stop", type=int, default=95)
    args = parser.parse_args()

    try:
        domains = parse_domains(args.domain)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not 1 <= args.threshold_start <= args.threshold_stop <= 99:
        raise SystemExit("Threshold bounds must satisfy 1 <= start <= stop <= 99")

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise SystemExit(f"model does not exist: {model_path}")
    detector = UltralyticsDetector(
        str(model_path),
        confidence=args.min_confidence,
        iou=args.nms_iou,
        image_size=args.image_size,
    )
    validation: dict[str, dict] = {}
    for name, root in domains.items():
        truth = read_ground_truth(root / "images" / "val", root / "labels" / "val")
        predictions = predict(detector, root / "images" / "val")
        validation[name] = {
            "root": str(root),
            "ground_truth_count": len(truth),
            "prediction_count_at_min_confidence": len(predictions),
            "truth": truth,
            "predictions": predictions,
        }

    curve: list[dict] = []
    for index in range(args.threshold_start, args.threshold_stop + 1):
        threshold = index / 100.0
        domain_metrics = {
            name: evaluate_threshold(
                payload["truth"], payload["predictions"], threshold, args.iou
            )
            for name, payload in validation.items()
        }
        curve.append({
            "confidence": threshold,
            "domains": domain_metrics,
            "aggregate": score_threshold(domain_metrics),
        })
    selected, rule = select_threshold(curve, args.target_recall)

    payload = {
        "schema": "sanitation-cross-domain-threshold-selection/1",
        "selection_split": "val",
        "model": str(model_path),
        "model_sha256": file_sha256(model_path),
        "iou": args.iou,
        "nms_iou": args.nms_iou,
        "selection_rule": rule,
        "selected_confidence": selected["confidence"],
        "validation": selected,
        "domains": {
            name: {
                **domain_input_lock(Path(item["root"])),
                "ground_truth_count": item["ground_truth_count"],
                "prediction_count_at_min_confidence": item["prediction_count_at_min_confidence"],
            }
            for name, item in validation.items()
        },
        "qualification": {
            "public_validation_candidate": True,
            "target_vehicle_accuracy": "not_run",
            "authorized_for_autonomous_cleaning": False,
        },
        "warning": (
            "The threshold is selected using validation only. Held-out tests and target-vehicle "
            "acceptance must remain separate."
        ),
        "curve": curve,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "curve"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
