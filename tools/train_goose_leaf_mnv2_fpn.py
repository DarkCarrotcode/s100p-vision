#!/usr/bin/env python3
"""Train a PTQ-oriented MobileNetV2/FPN leaf coverage candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights

from leaf_mnv2_fpn_model import LeafMobileNetV2FPN
from train_goose_leaf_lraspp import (
    GooseLeafSemanticDataset,
    LeafRecord,
    _dice_loss,
    _metrics,
    _original_resolution_metrics,
    _threshold_scan,
    _validation_cache,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def records_from_lock(lock: dict, section: str) -> list[LeafRecord]:
    rows = lock.get(section)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"dataset lock section is empty: {section}")
    records: list[LeafRecord] = []
    for row in rows:
        image = local_path(str(row["image"]))
        mask = local_path(str(row["mask"]))
        if sha256(image) != row["image_sha256"] or sha256(mask) != row["mask_sha256"]:
            raise ValueError(f"dataset lock hash mismatch: {image}")
        records.append(
            LeafRecord(
                image=image,
                mask=mask,
                sequence=str(row["sequence"]),
                positive=bool(row["positive"]),
            )
        )
    return records


def fingerprint(records: list[LeafRecord]) -> str:
    rows = [
        {
            "image": str(record.image),
            "image_sha256": sha256(record.image),
            "mask": str(record.mask),
            "mask_sha256": sha256(record.mask),
            "sequence": record.sequence,
            "positive": record.positive,
        }
        for record in records
    ]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.width % 32 or args.height % 32:
        raise ValueError("input dimensions must be divisible by 32")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("this experiment requires the available CUDA workstation")

    lock_path = args.dataset_lock.resolve()
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("schema") != "goose-leaf-semantic-dataset-lock/2":
        raise ValueError("unexpected dataset lock schema")
    if lock.get("sequence_overlap") or lock.get("train_holdout_overlap") or lock.get("validation_holdout_overlap"):
        raise ValueError("dataset lock sequence isolation failed")
    leaf_id = int(lock["leaf_id"])
    train_records = records_from_lock(lock, "train")
    validation_records = records_from_lock(lock, "validation")
    holdout_records = records_from_lock(lock, "holdout")
    train_sequences = {record.sequence for record in train_records}
    validation_sequences = {record.sequence for record in validation_records}
    holdout_sequences = {record.sequence for record in holdout_records}
    if train_sequences & validation_sequences or train_sequences & holdout_sequences or validation_sequences & holdout_sequences:
        raise ValueError("sequence overlap was reconstructed from locked rows")

    args.output.mkdir(parents=True)
    shutil.copyfile(lock_path, args.output / "source_dataset_lock.json")
    train_fingerprint = fingerprint(train_records)
    validation_fingerprint = fingerprint(validation_records)
    holdout_fingerprint = fingerprint(holdout_records)
    if train_fingerprint != lock["train_fingerprint"] or validation_fingerprint != lock["validation_fingerprint"] or holdout_fingerprint != lock["holdout_fingerprint"]:
        raise ValueError("reconstructed dataset fingerprint does not match lock")

    train_dataset = GooseLeafSemanticDataset(
        train_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        augment=True,
    )
    validation_dataset = GooseLeafSemanticDataset(
        validation_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        augment=False,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    foreground = 0
    pixels = 0
    for record in train_records:
        with Image.open(record.mask) as handle:
            mask = np.asarray(handle)
        foreground += int(np.count_nonzero(mask == leaf_id))
        pixels += int(mask.size)
    positive_weight = min(10.0, math.sqrt((pixels - foreground) / max(1, foreground)))
    class_weights = torch.tensor([1.0, positive_weight], device=device)

    model = LeafMobileNetV2FPN(pretrained_backbone=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_loss = float("inf")
    stale_epochs = 0
    log_path = args.output / "training_log.jsonl"
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        started = time.perf_counter()
        for images, targets, _indices in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(images)["out"]
                loss = F.cross_entropy(logits, targets, weight=class_weights) + _dice_loss(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        probabilities, truths, soft_dice = _validation_cache(model, validation_loader, device)
        fixed = _threshold_scan(probabilities, truths, [0.5])[0]
        validation_loss = 1.0 - soft_dice
        row = {
            "epoch": epoch,
            "train_loss": statistics.fmean(losses),
            "validation_soft_dice": soft_dice,
            "validation_selection_loss": validation_loss,
            "validation_fixed_050": fixed,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "arguments": vars(args), "train_fingerprint": train_fingerprint, "validation_fingerprint": validation_fingerprint},
            args.output / "last.pt",
        )
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            stale_epochs = 0
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "arguments": vars(args), "train_fingerprint": train_fingerprint, "validation_fingerprint": validation_fingerprint},
                args.output / "best.pt",
            )
        else:
            stale_epochs += 1
        if epoch >= 14 and stale_epochs >= args.patience:
            break

    best = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    probabilities, truths, soft_dice = _validation_cache(model, validation_loader, device)
    scan = _threshold_scan(
        probabilities, truths, [round(value / 100.0, 2) for value in range(5, 96, 5)]
    )
    selected = max(scan, key=lambda row: (row["f1"], row["recall"], -row["threshold"]))
    validation_original = _original_resolution_metrics(
        model,
        validation_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        threshold=float(selected["threshold"]),
        device=device,
        examples=args.output / "examples" / "validation",
    )
    holdout_original = _original_resolution_metrics(
        model,
        holdout_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        threshold=float(selected["threshold"]),
        device=device,
        examples=args.output / "examples" / "holdout",
    )
    weight_file = Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / Path(MobileNet_V2_Weights.DEFAULT.url).name
    log_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
    selected_epoch = next(row for row in log_rows if int(row["epoch"]) == int(best["epoch"]))
    report = {
        "schema": "goose-leaf-mnv2-fpn-experiment/1.0",
        "evidence_scope": "public_goose_sequence_holdout",
        "architecture": "MobileNetV2 ImageNet backbone plus Conv/ReLU FPN decoder; no SE or HardSwish",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape_nchw": [1, 3, args.height, args.width],
        "pretrained_backbone": {"url": MobileNet_V2_Weights.DEFAULT.url, "file": str(weight_file), "sha256": sha256(weight_file)},
        "dataset": {
            "lock": str(lock_path),
            "lock_sha256": sha256(lock_path),
            "train_images": len(train_records),
            "validation_images": len(validation_records),
            "holdout_images": len(holdout_records),
            "train_fingerprint": train_fingerprint,
            "validation_fingerprint": validation_fingerprint,
            "holdout_fingerprint": holdout_fingerprint,
            "sequence_overlap": [],
            "foreground_fraction": foreground / pixels,
            "positive_class_weight": positive_weight,
        },
        "training": {
            "requested_epochs": args.epochs,
            "completed_epochs": len(log_rows),
            "best_epoch": int(best["epoch"]),
            "best_validation_selection_loss": selected_epoch["validation_selection_loss"],
            "validation_soft_dice": soft_dice,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "best_checkpoint": str(args.output / "best.pt"),
            "best_checkpoint_sha256": sha256(args.output / "best.pt"),
        },
        "resized_validation_threshold_scan": scan,
        "selected_threshold": selected["threshold"],
        "original_resolution_validation": validation_original,
        "original_resolution_holdout": holdout_original,
        "qualification": {
            "float_public_holdout_measured": True,
            "onnx_equivalence": False,
            "hbm_compiled": False,
            "hbm_public_holdout": False,
            "target_vehicle": False,
            "production": False,
            "motion": False,
        },
        "limitations": [
            "GOOSE is public off-road robot imagery, not target sanitation vehicle data.",
            "The holdout was excluded from epoch and threshold selection.",
            "Workstation FP32 results do not imply ONNX/HBM INT8 accuracy or S100P latency.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_epoch": best["epoch"], "selected_threshold": selected["threshold"], "validation": validation_original["micro"], "holdout": holdout_original["micro"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
