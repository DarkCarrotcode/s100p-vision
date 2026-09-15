from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.evaluate_roadwork_obstacle_candidate import (
    EXPECTED_NAMES,
    validate_candidate_contract,
)


EXPECTED_CLASSES = tuple(EXPECTED_NAMES.values())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_paths(weights_dir: Path, include_best_last: bool) -> list[Path]:
    candidates = sorted(
        weights_dir.glob("epoch*.pt"),
        key=lambda path: int(path.stem.removeprefix("epoch")),
    )
    if include_best_last:
        candidates.extend(
            path for path in (weights_dir / "best.pt", weights_dir / "last.pt")
            if path.is_file()
        )
    if not candidates:
        raise ValueError(f"no checkpoint candidates found in {weights_dir}")
    return candidates


def metric_payload(metric, class_id: int) -> dict[str, float]:
    indices = list(map(int, metric.ap_class_index))
    if class_id not in indices:
        return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0}
    precision, recall, map50, map50_95 = metric.class_result(indices.index(class_id))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "map50": float(map50),
        "map50_95": float(map50_95),
    }


def summarize_classes(classes: dict[str, dict[str, dict[str, float]]]) -> dict[str, float]:
    if tuple(classes) != EXPECTED_CLASSES:
        raise ValueError(f"classes must be ordered exactly as {EXPECTED_CLASSES}")
    mask_map50 = [float(classes[name]["mask"]["map50"]) for name in EXPECTED_CLASSES]
    mask_recall = [float(classes[name]["mask"]["recall"]) for name in EXPECTED_CLASSES]
    box_map50 = [float(classes[name]["box"]["map50"]) for name in EXPECTED_CLASSES]
    mask_map50_95 = [
        float(classes[name]["mask"]["map50_95"]) for name in EXPECTED_CLASSES
    ]
    values = mask_map50 + mask_recall + box_map50 + mask_map50_95
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("all checkpoint metrics must be finite values between zero and one")
    harmonic_mask_map50 = len(mask_map50) / sum(
        1.0 / max(value, 1e-12) for value in mask_map50
    )
    return {
        "minimum_class_mask_map50": min(mask_map50),
        "harmonic_mean_class_mask_map50": harmonic_mask_map50,
        "minimum_class_mask_recall": min(mask_recall),
        "minimum_class_box_map50": min(box_map50),
        "minimum_class_mask_map50_95": min(mask_map50_95),
    }


def select_candidate(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError("at least one checkpoint candidate is required")
    return max(
        candidates,
        key=lambda item: (
            float(item["selection_metrics"]["minimum_class_mask_map50"]),
            float(item["selection_metrics"]["harmonic_mean_class_mask_map50"]),
            float(item["selection_metrics"]["minimum_class_mask_recall"]),
            float(item["selection_metrics"]["minimum_class_box_map50"]),
            float(item["selection_metrics"]["minimum_class_mask_map50_95"]),
            item["model"],
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a two-role ROADWork obstacle checkpoint using validation only"
    )
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-best-last", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights_dir = args.weights_dir.resolve()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    conversion_report, conversion = validate_candidate_contract(dataset)
    rows = []
    validation_root = output.parent / f"{output.stem}_validation_runs"
    for model_path in checkpoint_paths(weights_dir, args.include_best_last):
        model = YOLO(str(model_path))
        names = {int(key): str(value) for key, value in model.names.items()}
        if names != EXPECTED_NAMES:
            raise ValueError(
                f"{model_path.name} class contract must be {EXPECTED_NAMES}, got {names}"
            )
        metrics = model.val(
            data=str(dataset),
            split="val",
            imgsz=args.image_size,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            conf=0.001,
            iou=0.6,
            max_det=1000,
            plots=False,
            save_json=False,
            verbose=False,
            project=str(validation_root),
            name=model_path.stem,
            exist_ok=True,
        )
        classes = {
            name: {
                "box": metric_payload(metrics.box, class_id),
                "mask": metric_payload(metrics.seg, class_id),
            }
            for class_id, name in EXPECTED_NAMES.items()
        }
        row = {
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
            "classes": classes,
            "selection_metrics": summarize_classes(classes),
            "overall": {
                "box": dict(zip(
                    ("precision", "recall", "map50", "map50_95"),
                    map(float, metrics.box.mean_results()),
                )),
                "mask": dict(zip(
                    ("precision", "recall", "map50", "map50_95"),
                    map(float, metrics.seg.mean_results()),
                )),
            },
        }
        rows.append(row)
        print(json.dumps({
            "evaluated": model_path.name,
            **row["selection_metrics"],
        }, ensure_ascii=False))

    selected = select_candidate(rows)
    report = {
        "schema": "roadwork-obstacle-checkpoint-selection/1",
        "selection_split": "val",
        "selection_rule": (
            "Maximize the weaker class mask mAP50, then harmonic class mask mAP50, "
            "weaker mask recall, weaker box mAP50 and weaker mask mAP50-95. No target-vehicle "
            "test data is opened or used."
        ),
        "expected_runtime_classes": list(EXPECTED_CLASSES),
        "dataset": str(dataset),
        "dataset_sha256": sha256_file(dataset),
        "conversion_report": str(conversion_report),
        "conversion_report_sha256": sha256_file(conversion_report),
        "validation_images": int(conversion["splits"]["val"]["images"]),
        "validation_source_groups": len({
            record["source_group"] for record in conversion["splits"]["val"]["records"]
        }),
        "image_size": args.image_size,
        "selected_model": selected["model"],
        "selected_model_sha256": selected["model_sha256"],
        "selected_metrics": selected["selection_metrics"],
        "candidates": rows,
        "scope": "ROADWork source-domain obstacle pretraining candidate only.",
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_model": report["selected_model"],
        "selected_model_sha256": report["selected_model_sha256"],
        "selected_metrics": report["selected_metrics"],
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
