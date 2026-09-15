from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


EXPECTED_CLASSES = (
    "candidate_plastic",
    "candidate_pile",
    "candidate_face_mask",
    "bin",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_values(metric, class_id: int) -> dict[str, float]:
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


def summarize_classes(classes: dict[str, dict[str, float]]) -> dict[str, float]:
    if set(classes) != set(EXPECTED_CLASSES):
        raise ValueError(f"classes must be exactly {list(EXPECTED_CLASSES)}")
    map50 = [float(classes[name]["map50"]) for name in EXPECTED_CLASSES]
    map50_95 = [float(classes[name]["map50_95"]) for name in EXPECTED_CLASSES]
    recalls = [float(classes[name]["recall"]) for name in EXPECTED_CLASSES]
    values = map50 + map50_95 + recalls
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("all class metrics must be finite values between zero and one")
    harmonic_map50 = len(map50) / sum(1.0 / max(value, 1e-12) for value in map50)
    return {
        "minimum_class_map50": min(map50),
        "harmonic_mean_class_map50": harmonic_map50,
        "macro_mean_class_map50": sum(map50) / len(map50),
        "minimum_class_recall": min(recalls),
        "minimum_class_map50_95": min(map50_95),
    }


def select_candidate(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError("at least one checkpoint candidate is required")
    return max(
        candidates,
        key=lambda item: (
            float(item["aggregate"]["minimum_class_map50"]),
            float(item["aggregate"]["harmonic_mean_class_map50"]),
            float(item["aggregate"]["macro_mean_class_map50"]),
            float(item["aggregate"]["minimum_class_recall"]),
            float(item["overall"]["map50_95"]),
            item["model"],
        ),
    )


def checkpoint_paths(weights_dir: Path, include_best_last: bool) -> list[Path]:
    candidates = sorted(
        weights_dir.glob("epoch*.pt"),
        key=lambda path: int(path.stem.removeprefix("epoch")),
    )
    if include_best_last:
        candidates.extend(path for path in (weights_dir / "best.pt", weights_dir / "last.pt") if path.is_file())
    if not candidates:
        raise ValueError(f"no epoch checkpoints found in {weights_dir}")
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a pLitter candidate checkpoint without allowing a rare class to collapse"
    )
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dataset-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-best-last", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights_dir = args.weights_dir.resolve()
    data = args.data.resolve()
    dataset_report = args.dataset_report.resolve()
    output = args.output.resolve()
    for required in (data, dataset_report):
        if not required.is_file():
            raise SystemExit(f"required file does not exist: {required}")

    rows = []
    for model_path in checkpoint_paths(weights_dir, args.include_best_last):
        model = YOLO(str(model_path))
        names = tuple(dict(model.names)[index] for index in sorted(dict(model.names)))
        if names != EXPECTED_CLASSES:
            raise ValueError(
                f"{model_path.name} classes {names!r} do not match safe runtime roles {EXPECTED_CLASSES!r}"
            )
        metrics = model.val(
            data=str(data),
            split="val",
            imgsz=args.image_size,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            plots=False,
            save_json=False,
            verbose=False,
            project=str(output.parent / "checkpoint_validation_runs"),
            name=model_path.stem,
            exist_ok=True,
        )
        classes = {
            name: class_values(metrics.box, class_id)
            for class_id, name in enumerate(EXPECTED_CLASSES)
        }
        rows.append(
            {
                "model": str(model_path),
                "sha256": file_sha256(model_path),
                "classes": classes,
                "aggregate": summarize_classes(classes),
                "overall": dict(
                    zip(
                        ("precision", "recall", "map50", "map50_95"),
                        map(float, metrics.box.mean_results()),
                    )
                ),
            }
        )
        print(json.dumps({"evaluated": model_path.name, **rows[-1]["aggregate"]}, ensure_ascii=False))

    selected = select_candidate(rows)
    report = {
        "schema": "sanitation-candidate-checkpoint-selection/1",
        "selection_split": "val",
        "selection_rule": (
            "maximize minimum per-class validation mAP50; then harmonic and macro class mAP50, "
            "minimum recall, and overall mAP50-95. Test is never used for checkpoint selection"
        ),
        "expected_runtime_classes": list(EXPECTED_CLASSES),
        "scope": (
            "pLitter candidate-search/bin-obstacle pretraining only; candidate_* output cannot "
            "create sweepable litter without the separate promotion gate"
        ),
        "data": str(data),
        "data_sha256": file_sha256(data),
        "dataset_report": str(dataset_report),
        "dataset_report_sha256": file_sha256(dataset_report),
        "image_size": args.image_size,
        "selected_model": selected["model"],
        "selected_sha256": selected["sha256"],
        "selected_aggregate": selected["aggregate"],
        "candidates": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("selected_model", "selected_sha256", "selected_aggregate")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
