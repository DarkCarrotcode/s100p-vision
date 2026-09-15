from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_role_contract(data_path: Path, report: dict | None) -> None:
    """Fail closed when a candidate-only dataset is mislabeled as sweepable litter."""
    plitter_schemas = {
        "plitterstreet-candidate-detection-subset/1",
        "plitterstreet-candidate-detection-subset/2",
    }
    if not isinstance(report, dict):
        return
    schema = report.get("schema")
    if schema in plitter_schemas:
        expected = ["candidate_plastic", "candidate_pile", "candidate_face_mask", "bin"]
        contract_name = "candidate dataset"
    elif schema == "roadwork-obstacle-yolo-dataset/1":
        expected = ["static_obstacle", "dynamic_obstacle"]
        contract_name = "ROADWork obstacle dataset"
        if report.get("candidate_training_eligible") is not True:
            raise ValueError("ROADWork dataset is not eligible for candidate training")
        if report.get("target_vehicle_deployment_eligible") is not False:
            raise ValueError("ROADWork public data cannot claim target-vehicle deployment eligibility")
        if report.get("motion_authorized") is not False:
            raise ValueError("ROADWork public data cannot authorize motion")
    elif schema == "lost-and-found-yolo-conversion/1":
        expected = ["road_hazard"]
        contract_name = "LostAndFound research-only road-hazard dataset"
        if report.get("commercial_training_or_deployment_eligible") is not False:
            raise ValueError("LostAndFound commercial eligibility must remain false")
        if report.get("target_vehicle_deployment_eligible") is not False:
            raise ValueError("LostAndFound cannot claim target-vehicle deployment eligibility")
        if report.get("motion_authorized") is not False:
            raise ValueError("LostAndFound cannot authorize motion")
    else:
        return
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to validate candidate dataset roles") from error
    payload = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    raw_names = payload.get("names") if isinstance(payload, dict) else None
    if isinstance(raw_names, dict):
        names = [str(raw_names[key]) for key in sorted(raw_names, key=int)]
    elif isinstance(raw_names, list):
        names = [str(value) for value in raw_names]
    else:
        raise ValueError("candidate dataset YAML requires indexed class names")
    if names != expected:
        raise ValueError(
            f"{contract_name} class roles must be exactly {expected}, got {names}"
        )


def find_dataset_report_path(data_path: Path) -> Path | None:
    candidates = [
        data_path.parent / "report.json",
        data_path.parent / "conversion_report.json",
        data_path.parent / "joint_report.json",
    ]
    existing = [path for path in candidates if path.is_file()]
    if len(existing) > 1:
        raise ValueError(
            "dataset directory contains multiple recognized reports; "
            "refusing an ambiguous training contract"
        )
    return existing[0] if existing else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Ultralytics training entry point")
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--rect",
        action="store_true",
        help="Use minimum-padding rectangular batches for fixed-aspect road bands",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--final-learning-rate-factor", type=float)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument(
        "--save-period", type=int, default=-1,
        help="Save an epoch checkpoint every N epochs; use 1 for cross-domain model selection",
    )
    parser.add_argument(
        "--cache",
        default="disk",
        choices=("disk", "ram", "none"),
        help="Disk is the safe default for high-resolution public datasets",
    )
    args = parser.parse_args()
    try:
        import polars
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(
            "Polars, PyTorch, and Ultralytics are required before training starts; "
            "Ultralytics imports Polars while saving checkpoints"
        ) from error
    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but unavailable")
    data_path = Path(args.data).resolve()
    model_path = Path(args.model).resolve()
    dataset_report_path = find_dataset_report_path(data_path)
    dataset_report = (
        json.loads(dataset_report_path.read_text(encoding="utf-8"))
        if dataset_report_path is not None else None
    )
    validate_dataset_role_contract(data_path, dataset_report)
    started = time.time()
    model = YOLO(args.model)
    optimizer_overrides = {}
    if args.learning_rate is not None:
        optimizer_overrides["lr0"] = args.learning_rate
    if args.final_learning_rate_factor is not None:
        optimizer_overrides["lrf"] = args.final_learning_rate_factor
    results = model.train(
        data=str(data_path),
        imgsz=args.image_size,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        cache=False if args.cache == "none" else args.cache,
        seed=42,
        deterministic=True,
        amp=True,
        plots=True,
        close_mosaic=args.close_mosaic,
        rect=args.rect,
        save_period=args.save_period,
        optimizer=args.optimizer,
        warmup_epochs=args.warmup_epochs,
        cos_lr=args.cos_lr,
        verbose=True,
        **optimizer_overrides,
    )
    save_dir = Path(results.save_dir)
    summary = {
        "model": str(model_path),
        "model_sha256": sha256(model_path) if model_path.is_file() else None,
        "data": str(data_path),
        "data_sha256": sha256(data_path),
        "dataset_report": str(dataset_report_path) if dataset_report_path is not None else None,
        "dataset_report_sha256": (
            sha256(dataset_report_path) if dataset_report_path is not None else None
        ),
        "dataset_report_schema": (
            dataset_report.get("schema") if isinstance(dataset_report, dict) else None
        ),
        "candidate_training_eligible": (
            dataset_report.get("candidate_training_eligible")
            if isinstance(dataset_report, dict) else None
        ),
        "dataset_training_role": (
            dataset_report.get("training_role") if isinstance(dataset_report, dict) else None
        ),
        "dataset_prohibited_use": (
            dataset_report.get("prohibited_use") if isinstance(dataset_report, dict) else None
        ),
        "epochs_requested": args.epochs,
        "ultralytics_version": __import__("ultralytics").__version__,
        "polars_version": polars.__version__,
        "torch_version": torch.__version__,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "final_learning_rate_factor": args.final_learning_rate_factor,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": args.close_mosaic,
        "cos_lr": args.cos_lr,
        "rectangular_batches": args.rect,
        "save_period": args.save_period,
        "elapsed_s": time.time() - started,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "best_model": str((save_dir / "weights" / "best.pt").resolve()),
        "last_model": str((save_dir / "weights" / "last.pt").resolve()),
    }
    (save_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
