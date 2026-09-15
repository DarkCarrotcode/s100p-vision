from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".torch_cache"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import lraspp_mobilenet_v3_large


@dataclass(frozen=True)
class DualRecord:
    image: Path
    leaf_mask: Path
    surface_mask: Path
    sequence: str
    image_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_records(leaf_section: dict, surface_section: dict) -> list[DualRecord]:
    leaf_by_image = {str(Path(row["source_image"]).resolve()): row for row in leaf_section["records"]}
    surface_by_image = {str(Path(row["source_image"]).resolve()): row for row in surface_section["records"]}
    if set(leaf_by_image) != set(surface_by_image):
        raise ValueError("leaf and surface splits do not contain exactly the same source images")
    result = []
    for image_key in sorted(leaf_by_image):
        leaf = leaf_by_image[image_key]
        surface = surface_by_image[image_key]
        image = Path(image_key)
        leaf_mask = Path(leaf["source_mask"]).resolve()
        surface_mask = Path(surface["source_mask"]).resolve()
        for path in (image, leaf_mask, surface_mask):
            if not path.is_file():
                raise FileNotFoundError(path)
        image_sha = _sha256(image)
        declared = surface.get("source_image_sha256")
        if declared and declared != image_sha:
            raise ValueError(f"surface image hash mismatch: {image}")
        result.append(DualRecord(
            image, leaf_mask, surface_mask, image.parent.name, image_sha
        ))
    if not result:
        raise ValueError("dual semantic split is empty")
    return result


def _fingerprint(records: list[DualRecord]) -> tuple[str, list[dict]]:
    rows = [{
        "image": str(record.image),
        "image_sha256": record.image_sha256,
        "leaf_mask": str(record.leaf_mask),
        "leaf_mask_sha256": _sha256(record.leaf_mask),
        "surface_mask": str(record.surface_mask),
        "surface_mask_sha256": _sha256(record.surface_mask),
        "sequence": record.sequence,
    } for record in records]
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), rows


class DualDataset(Dataset):
    def __init__(self, records: list[DualRecord], height: int, width: int, augment: bool):
        self.records = records
        self.height = height
        self.width = width
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.image) as handle:
            image = handle.convert("RGB")
        with Image.open(record.leaf_mask) as handle:
            leaf = Image.fromarray((np.asarray(handle) == 5).astype(np.uint8), mode="L")
        with Image.open(record.surface_mask) as handle:
            surface = Image.fromarray((np.asarray(handle) == 1).astype(np.uint8), mode="L")
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                leaf = leaf.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                surface = surface.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.80, 1.20))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.80, 1.20))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.80, 1.20))
        image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        leaf = leaf.resize((self.width, self.height), Image.Resampling.NEAREST)
        surface = surface.resize((self.width, self.height), Image.Resampling.NEAREST)
        values = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        values = (torch.from_numpy(values) - self.mean) / self.std
        return (
            values,
            torch.from_numpy(np.asarray(leaf, dtype=np.uint8).copy()).long(),
            torch.from_numpy(np.asarray(surface, dtype=np.uint8).copy()).long(),
            index,
        )


class DualLRASPP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = lraspp_mobilenet_v3_large(
            weights=None, weights_backbone=None, num_classes=2
        )
        self.backbone = base.backbone
        self.leaf_classifier = base.classifier
        self.surface_classifier = deepcopy(base.classifier)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = images.shape[-2:]
        features = self.backbone(images)
        leaf = F.interpolate(
            self.leaf_classifier(features), size=size, mode="bilinear", align_corners=False
        )
        surface = F.interpolate(
            self.surface_classifier(features), size=size, mode="bilinear", align_corners=False
        )
        return leaf, surface


def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = logits.softmax(dim=1)[:, 1]
    truth = target.float()
    intersection = (probability * truth).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + truth.sum(dim=(1, 2))
    return 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def _metrics(probabilities: list[np.ndarray], truths: list[np.ndarray], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for probability, truth in zip(probabilities, truths):
        prediction = probability >= threshold
        tp += int(np.count_nonzero(prediction & truth))
        fp += int(np.count_nonzero(prediction & ~truth))
        fn += int(np.count_nonzero(~prediction & truth))
        tn += int(np.count_nonzero(~prediction & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    nonforeground_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": threshold,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision, "recall": recall, "iou": iou, "f1": f1,
        "nonforeground_recall": nonforeground_recall,
    }


@torch.no_grad()
def _cache(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    leaf_probabilities: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    surface_probabilities: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    leaf_truths: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    surface_truths: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    leaf_intersection = leaf_denominator = 0.0
    surface_intersection = surface_denominator = 0.0
    for images, leaf, surface, indices in loader:
        leaf_logits, surface_logits = model(images.to(device, non_blocking=True))
        leaf_probability = leaf_logits.softmax(dim=1)[:, 1].cpu().numpy()
        surface_probability = surface_logits.softmax(dim=1)[:, 1].cpu().numpy()
        leaf_np = leaf.numpy().astype(bool)
        surface_np = surface.numpy().astype(bool)
        leaf_intersection += float((leaf_probability * leaf_np).sum())
        leaf_denominator += float(leaf_probability.sum() + leaf_np.sum())
        surface_intersection += float((surface_probability * surface_np).sum())
        surface_denominator += float(surface_probability.sum() + surface_np.sum())
        for batch_index, record_index in enumerate(indices.tolist()):
            leaf_probabilities[record_index] = leaf_probability[batch_index]
            surface_probabilities[record_index] = surface_probability[batch_index]
            leaf_truths[record_index] = leaf_np[batch_index]
            surface_truths[record_index] = surface_np[batch_index]
    return {
        "leaf_probabilities": leaf_probabilities,
        "surface_probabilities": surface_probabilities,
        "leaf_truths": leaf_truths,
        "surface_truths": surface_truths,
        "leaf_soft_dice": (2 * leaf_intersection + 1) / (leaf_denominator + 1),
        "surface_soft_dice": (2 * surface_intersection + 1) / (surface_denominator + 1),
    }


def _positive_weight(records: list[DualRecord], mask_name: str, foreground_id: int) -> float:
    foreground = total = 0
    for record in records:
        with Image.open(getattr(record, mask_name)) as handle:
            values = np.asarray(handle)
        foreground += int(np.count_nonzero(values == foreground_id))
        total += int(values.size)
    return min(10.0, math.sqrt((total - foreground) / max(1, foreground)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train shared-backbone leaf + hardscape LR-ASPP")
    parser.add_argument("--leaf-conversion", required=True)
    parser.add_argument("--surface-conversion", required=True)
    parser.add_argument("--leaf-checkpoint", required=True)
    parser.add_argument("--surface-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--holdout-sequence", action="append", default=[])
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--leaf-loss-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    if not math.isfinite(args.leaf_loss_weight) or args.leaf_loss_weight <= 0.0:
        raise ValueError("leaf loss weight must be positive and finite")
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    leaf_conversion_path = Path(args.leaf_conversion).resolve()
    surface_conversion_path = Path(args.surface_conversion).resolve()
    leaf_conversion = json.loads(leaf_conversion_path.read_text(encoding="utf-8"))
    surface_conversion = json.loads(surface_conversion_path.read_text(encoding="utf-8"))
    if surface_conversion.get("surface_policy") != "sweepable_hardscape_context":
        raise ValueError("dual training requires sweepable_hardscape_context policy")
    train_records = _load_records(leaf_conversion["train"], surface_conversion["train"])
    all_validation = _load_records(
        leaf_conversion["validation"], surface_conversion["validation"]
    )
    holdout_sequences = set(args.holdout_sequence)
    validation_records = [r for r in all_validation if r.sequence not in holdout_sequences]
    holdout_records = [r for r in all_validation if r.sequence in holdout_sequences]
    if not validation_records or not holdout_records:
        raise ValueError("validation selection and holdout must both be non-empty")
    train_sequences = {r.sequence for r in train_records}
    validation_sequences = {r.sequence for r in validation_records}
    actual_holdout_sequences = {r.sequence for r in holdout_records}
    if train_sequences & validation_sequences or train_sequences & actual_holdout_sequences or validation_sequences & actual_holdout_sequences:
        raise ValueError("sequence leakage")
    if actual_holdout_sequences != holdout_sequences:
        raise ValueError("unknown or empty holdout sequence")
    train_fingerprint, train_rows = _fingerprint(train_records)
    validation_fingerprint, validation_rows = _fingerprint(validation_records)
    holdout_fingerprint, holdout_rows = _fingerprint(holdout_records)
    lock = {
        "schema": "goose-dual-semantic-dataset-lock/1",
        "leaf_conversion": str(leaf_conversion_path),
        "leaf_conversion_sha256": _sha256(leaf_conversion_path),
        "surface_conversion": str(surface_conversion_path),
        "surface_conversion_sha256": _sha256(surface_conversion_path),
        "train_fingerprint": train_fingerprint,
        "validation_fingerprint": validation_fingerprint,
        "holdout_fingerprint": holdout_fingerprint,
        "train_sequences": sorted(train_sequences),
        "validation_sequences": sorted(validation_sequences),
        "holdout_sequences": sorted(actual_holdout_sequences),
        "train": train_rows, "validation": validation_rows, "holdout": holdout_rows,
    }
    lock_path = output / "dataset_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("dual training requires CUDA")
    train_dataset = DualDataset(train_records, args.height, args.width, True)
    validation_dataset = DualDataset(validation_records, args.height, args.width, False)
    holdout_dataset = DualDataset(holdout_records, args.height, args.width, False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, generator=generator)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    holdout_loader = DataLoader(holdout_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    leaf_checkpoint_path = Path(args.leaf_checkpoint).resolve()
    surface_checkpoint_path = Path(args.surface_checkpoint).resolve()
    leaf_checkpoint = torch.load(leaf_checkpoint_path, map_location="cpu", weights_only=True)
    surface_checkpoint = torch.load(surface_checkpoint_path, map_location="cpu", weights_only=True)
    leaf_single = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    surface_single = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    leaf_single.load_state_dict(leaf_checkpoint["model"])
    surface_single.load_state_dict(surface_checkpoint["model"])
    model = DualLRASPP()
    model.backbone.load_state_dict(leaf_single.backbone.state_dict())
    model.leaf_classifier.load_state_dict(leaf_single.classifier.state_dict())
    model.surface_classifier.load_state_dict(surface_single.classifier.state_dict())
    model.to(device)
    leaf_weight = torch.tensor([1.0, _positive_weight(train_records, "leaf_mask", 5)], device=device)
    surface_weight = torch.tensor([1.0, _positive_weight(train_records, "surface_mask", 1)], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_loss = math.inf
    log_path = output / "training_log.jsonl"
    completed = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        for images, leaf, surface, _ in train_loader:
            images = images.to(device, non_blocking=True)
            leaf = leaf.to(device, non_blocking=True)
            surface = surface.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                leaf_logits, surface_logits = model(images)
                leaf_loss = F.cross_entropy(leaf_logits, leaf, weight=leaf_weight) + _dice_loss(leaf_logits, leaf)
                surface_loss = F.cross_entropy(surface_logits, surface, weight=surface_weight) + _dice_loss(surface_logits, surface)
                loss = args.leaf_loss_weight * leaf_loss + surface_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        cache = _cache(model, validation_loader, device)
        validation_loss = (
            args.leaf_loss_weight * (1.0 - cache["leaf_soft_dice"])
            + (1.0 - cache["surface_soft_dice"])
        )
        row = {
            "epoch": epoch,
            "train_loss": statistics.fmean(losses),
            "validation_loss": validation_loss,
            "leaf_soft_dice": cache["leaf_soft_dice"],
            "surface_soft_dice": cache["surface_soft_dice"],
            "leaf_fixed_065": _metrics(cache["leaf_probabilities"], cache["leaf_truths"], 0.65),
            "surface_fixed_065": _metrics(cache["surface_probabilities"], cache["surface_truths"], 0.65),
            "seconds": time.perf_counter() - started,
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        completed = epoch
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "train_fingerprint": train_fingerprint,
                "validation_fingerprint": validation_fingerprint,
            }, output / "best.pt")
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    validation_cache = _cache(model, validation_loader, device)
    thresholds = [round(value, 2) for value in np.arange(0.05, 0.951, 0.05)]
    leaf_scan = [_metrics(validation_cache["leaf_probabilities"], validation_cache["leaf_truths"], value) for value in thresholds]
    surface_scan = [_metrics(validation_cache["surface_probabilities"], validation_cache["surface_truths"], value) for value in thresholds]
    leaf_selected = max(leaf_scan, key=lambda row: (row["f1"], row["precision"], row["threshold"]))
    eligible_surface = [row for row in surface_scan if row["iou"] >= 0.50 and row["nonforeground_recall"] >= 0.95]
    surface_selected = max(eligible_surface, key=lambda row: (row["f1"], row["iou"], row["threshold"])) if eligible_surface else max(surface_scan, key=lambda row: min(row["iou"] / 0.50, row["nonforeground_recall"] / 0.95))
    holdout_cache = _cache(model, holdout_loader, device)
    report = {
        "schema": "goose-dual-semantic-lraspp-experiment/1",
        "status": "public_source_domain_candidate_not_target_qualified",
        "architecture": "one MobileNetV3-Large backbone with separate LR-ASPP leaf and hardscape heads",
        "parameters": sum(p.numel() for p in model.parameters()),
        "single_model_parameters": sum(p.numel() for p in leaf_single.parameters()),
        "two_independent_model_parameters": sum(p.numel() for p in leaf_single.parameters()) + sum(p.numel() for p in surface_single.parameters()),
        "input_shape_nchw": [1, 3, args.height, args.width],
        "dataset": {
            "lock": str(lock_path), "lock_sha256": _sha256(lock_path),
            "train_images": len(train_records), "validation_images": len(validation_records),
            "holdout_images": len(holdout_records),
            "train_sequences": sorted(train_sequences),
            "validation_sequences": sorted(validation_sequences),
            "holdout_sequences": sorted(actual_holdout_sequences),
        },
        "initialization": {
            "leaf_checkpoint": str(leaf_checkpoint_path), "leaf_checkpoint_sha256": _sha256(leaf_checkpoint_path),
            "surface_checkpoint": str(surface_checkpoint_path), "surface_checkpoint_sha256": _sha256(surface_checkpoint_path),
            "backbone_source": "leaf_checkpoint",
        },
        "training": {"epochs": completed, "best_epoch": checkpoint["epoch"], "best_validation_loss": best_loss, "seed": args.seed, "leaf_loss_weight": args.leaf_loss_weight},
        "thresholds": {"leaf": leaf_selected["threshold"], "surface": surface_selected["threshold"]},
        "validation_selection": {"leaf": leaf_selected, "surface": surface_selected},
        "holdout": {
            "leaf": _metrics(holdout_cache["leaf_probabilities"], holdout_cache["leaf_truths"], leaf_selected["threshold"]),
            "surface": _metrics(holdout_cache["surface_probabilities"], holdout_cache["surface_truths"], surface_selected["threshold"]),
        },
        "qualification": {
            "surface_constraints_met_on_validation_selection": bool(eligible_surface),
            "target_vehicle_accuracy": False, "hbm_compiled": False,
            "s100p_qwen_sensevoice_concurrency": False, "motion_authorized": False,
        },
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
