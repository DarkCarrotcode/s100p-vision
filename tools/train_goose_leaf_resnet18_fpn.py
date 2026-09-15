#!/usr/bin/env python3
"""Train a standard-convolution ResNet18/FPN leaf coverage candidate."""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from leaf_resnet18_fpn_model import LeafResNet18FPN
from train_goose_leaf_lraspp import (
    GooseLeafSemanticDataset,
    _dice_loss,
    _original_resolution_metrics,
    _threshold_scan,
    _validation_cache,
)
from train_goose_leaf_mnv2_fpn import fingerprint, records_from_lock, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=9)
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.width % 32 or args.height % 32:
        raise ValueError("input dimensions must be divisible by 32")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch size and patience must be positive")
    if args.learning_rate <= 0.0 or args.weight_decay < 0.0:
        raise ValueError("optimizer parameters are invalid")


def main() -> None:
    args = parse_args()
    validate_args(args)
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
    overlap_keys = (
        "sequence_overlap",
        "train_holdout_overlap",
        "validation_holdout_overlap",
    )
    if any(lock.get(key) for key in overlap_keys):
        raise ValueError("dataset lock sequence isolation failed")
    leaf_id = int(lock["leaf_id"])
    train_records = records_from_lock(lock, "train")
    validation_records = records_from_lock(lock, "validation")
    holdout_records = records_from_lock(lock, "holdout")
    train_sequences = {row.sequence for row in train_records}
    validation_sequences = {row.sequence for row in validation_records}
    holdout_sequences = {row.sequence for row in holdout_records}
    if (
        train_sequences & validation_sequences
        or train_sequences & holdout_sequences
        or validation_sequences & holdout_sequences
    ):
        raise ValueError("sequence overlap reconstructed from locked rows")

    args.output.mkdir(parents=True)
    shutil.copyfile(lock_path, args.output / "source_dataset_lock.json")
    fingerprints = {
        "train": fingerprint(train_records),
        "validation": fingerprint(validation_records),
        "holdout": fingerprint(holdout_records),
    }
    for split, value in fingerprints.items():
        if value != lock[f"{split}_fingerprint"]:
            raise ValueError(f"{split} fingerprint differs from dataset lock")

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
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(args.seed),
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
    positive_weight = min(
        10.0, math.sqrt((pixels - foreground) / max(1, foreground))
    )
    class_weights = torch.tensor([1.0, positive_weight], device=device)

    model = LeafResNet18FPN(pretrained_backbone=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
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
                loss = F.cross_entropy(
                    logits, targets, weight=class_weights
                ) + _dice_loss(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        probabilities, truths, soft_dice = _validation_cache(
            model, validation_loader, device
        )
        fixed = _threshold_scan(probabilities, truths, [0.5])[0]
        selection_loss = 1.0 - soft_dice
        row = {
            "epoch": epoch,
            "train_loss": statistics.fmean(losses),
            "validation_soft_dice": soft_dice,
            "validation_selection_loss": selection_loss,
            "validation_fixed_050": fixed,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - started,
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "arguments": vars(args),
            "train_fingerprint": fingerprints["train"],
            "validation_fingerprint": fingerprints["validation"],
        }
        torch.save(checkpoint, args.output / "last.pt")
        if selection_loss < best_loss - 1e-5:
            best_loss = selection_loss
            stale_epochs = 0
            torch.save(checkpoint, args.output / "best.pt")
        else:
            stale_epochs += 1
        if epoch >= 14 and stale_epochs >= args.patience:
            break

    best = torch.load(
        args.output / "best.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best["model"])
    probabilities, truths, soft_dice = _validation_cache(
        model, validation_loader, device
    )
    scan = _threshold_scan(
        probabilities,
        truths,
        [round(value / 100.0, 2) for value in range(5, 96, 5)],
    )
    selected = max(
        scan, key=lambda row: (row["f1"], row["recall"], -row["threshold"])
    )
    threshold = float(selected["threshold"])
    validation_original = _original_resolution_metrics(
        model,
        validation_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        threshold=threshold,
        device=device,
        examples=args.output / "examples" / "validation",
    )
    holdout_original = _original_resolution_metrics(
        model,
        holdout_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        threshold=threshold,
        device=device,
        examples=args.output / "examples" / "holdout",
    )
    weight_file = (
        Path(os.environ["TORCH_HOME"])
        / "hub"
        / "checkpoints"
        / Path(ResNet18_Weights.DEFAULT.url).name
    )
    log_rows = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected_epoch = next(
        row for row in log_rows if int(row["epoch"]) == int(best["epoch"])
    )
    report = {
        "schema": "goose-leaf-resnet18-fpn-experiment/1.0",
        "evidence_scope": "public_goose_sequence_holdout",
        "architecture": "ResNet18 ImageNet backbone plus standard Conv/BN/ReLU FPN decoder; no depthwise, SE, HardSwish or ReLU6",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape_nchw": [1, 3, args.height, args.width],
        "pretrained_backbone": {
            "url": ResNet18_Weights.DEFAULT.url,
            "file": str(weight_file),
            "sha256": sha256(weight_file),
        },
        "dataset": {
            "lock": str(lock_path),
            "lock_sha256": sha256(lock_path),
            "train_images": len(train_records),
            "validation_images": len(validation_records),
            "holdout_images": len(holdout_records),
            "train_fingerprint": fingerprints["train"],
            "validation_fingerprint": fingerprints["validation"],
            "holdout_fingerprint": fingerprints["holdout"],
            "sequence_overlap": [],
            "foreground_fraction": foreground / pixels,
            "positive_class_weight": positive_weight,
        },
        "training": {
            "requested_epochs": args.epochs,
            "completed_epochs": len(log_rows),
            "best_epoch": int(best["epoch"]),
            "best_validation_selection_loss": selected_epoch[
                "validation_selection_loss"
            ],
            "validation_soft_dice": soft_dice,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "best_checkpoint": str(args.output / "best.pt"),
            "best_checkpoint_sha256": sha256(args.output / "best.pt"),
        },
        "resized_validation_threshold_scan": scan,
        "selected_threshold": threshold,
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
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best_epoch": best["epoch"],
                "selected_threshold": threshold,
                "validation": validation_original["micro"],
                "holdout": holdout_original["micro"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
