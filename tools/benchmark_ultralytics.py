from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * quantile)))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark an Ultralytics detector")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--images", required=True, help="Directory containing held-out images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--save-examples", type=int, default=24)
    parser.add_argument("--dataset-report")
    parser.add_argument(
        "--selection-report",
        help="Optional validation-only checkpoint-selection report that must bind the evaluated model",
    )
    args = parser.parse_args()

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("PyTorch and Ultralytics are required") from error

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    model_sha256 = file_sha256(model_path)
    selection_provenance = None
    if args.selection_report:
        selection_path = Path(args.selection_report).resolve()
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection.get("selection_split") != "val":
            raise ValueError("checkpoint selection must use only the validation split")
        if Path(selection.get("selected_model", "")).resolve() != model_path:
            raise ValueError("evaluated model does not match the selected model")
        if selection.get("selected_sha256") != model_sha256:
            raise ValueError("evaluated model hash does not match the selection report")
        selection_provenance = {
            "path": str(selection_path),
            "sha256": file_sha256(selection_path),
            "schema": selection.get("schema"),
            "selection_split": selection.get("selection_split"),
        }
    dataset_provenance = None
    if args.dataset_report:
        dataset_path = Path(args.dataset_report).resolve()
        dataset_payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        dataset_provenance = {
            "path": str(dataset_path),
            "sha256": file_sha256(dataset_path),
            "schema": dataset_payload.get("schema"),
            "training_role": dataset_payload.get("training_role"),
            "prohibited_use": dataset_payload.get("prohibited_use"),
        }
    image_paths = sorted(
        path for path in Path(args.images).resolve().rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No images found below {args.images}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.image_size,
        batch=16,
        device=args.device,
        project=str(output),
        name="validation",
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=False,
    )

    timing_images = [str(image_paths[index % len(image_paths)]) for index in range(args.warmup + args.iterations)]
    for path in timing_images[: args.warmup]:
        model.predict(path, imgsz=args.image_size, conf=args.confidence, device=args.device, verbose=False)
    if torch.cuda.is_available() and args.device != "cpu":
        torch.cuda.synchronize()
    latencies_ms: list[float] = []
    for path in timing_images[args.warmup :]:
        started = time.perf_counter()
        model.predict(path, imgsz=args.image_size, conf=args.confidence, device=args.device, verbose=False)
        if torch.cuda.is_available() and args.device != "cpu":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

    examples = [str(path) for path in image_paths[: args.save_examples]]
    # Fixed-shape exports use batch=1 for BPU conversion. Supplying a list to
    # Ultralytics would batch all examples and violate that input contract, so
    # save examples one at a time for every backend.
    for example in examples:
        model.predict(
            example,
            imgsz=args.image_size,
            conf=args.confidence,
            device=args.device,
            project=str(output),
            name="predictions",
            exist_ok=True,
            save=True,
            verbose=False,
        )

    box = getattr(metrics, "box", None)
    mask = getattr(metrics, "seg", None)
    names = dict(metrics.names)
    summary = {
        "model": str(model_path),
        "model_sha256": model_sha256,
        "dataset": str(data_path),
        "dataset_yaml_sha256": file_sha256(data_path),
        "dataset_provenance": dataset_provenance,
        "checkpoint_selection": selection_provenance,
        "split": args.split,
        "image_count": len(image_paths),
        "image_size": args.image_size,
        "confidence": args.confidence,
        "validation_metric_note": (
            "Ultralytics validation precision/recall are selected from its PR curve and are not "
            "the frozen --confidence operating point. mAP integrates the curve. Use "
            "tools/evaluate_fixed_threshold.py for TP/FP/FN, precision, recall and F1 at the "
            "deployed confidence threshold."
        ),
        "validation": {
            "precision": float(box.mp) if box is not None else None,
            "recall": float(box.mr) if box is not None else None,
            "map50": float(box.map50) if box is not None else None,
            "map50_95": float(box.map) if box is not None else None,
        },
        "per_class_validation": {
            names[class_id]: class_values(box, class_id)
            for class_id in sorted(names)
        } if box is not None else None,
        "mask_validation": {
            "precision": float(mask.mp) if mask is not None else None,
            "recall": float(mask.mr) if mask is not None else None,
            "map50": float(mask.map50) if mask is not None else None,
            "map50_95": float(mask.map) if mask is not None else None,
        } if mask is not None else None,
        "single_image_latency_ms": {
            "iterations": len(latencies_ms),
            "mean": statistics.fmean(latencies_ms),
            "median": statistics.median(latencies_ms),
            "p95": percentile(latencies_ms, 0.95),
            "p99": percentile(latencies_ms, 0.99),
            "fps_from_mean": 1000.0 / statistics.fmean(latencies_ms),
        },
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device != "cpu" else "cpu",
        "scope_warning": (
            "Latency is a PyTorch host benchmark, not an RDK S100P BPU result. "
            "Dataset metrics are valid only for this held-out split, not the target vehicle domain."
        ),
        "test_usage_policy": (
            "This test result is diagnostic only and must not be used to select a checkpoint, "
            "confidence threshold, augmentation, or training hyperparameter."
            if args.split == "test" else None
        ),
    }
    (output / "benchmark.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
