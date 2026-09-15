from __future__ import annotations

import argparse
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
from typing import Iterable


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
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large


@dataclass(frozen=True)
class LeafRecord:
    image: Path
    mask: Path
    sequence: str
    positive: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records(section: dict, leaf_id: int) -> list[LeafRecord]:
    result: list[LeafRecord] = []
    for row in section.get("records", []):
        image = Path(row["source_image"]).resolve()
        mask = Path(row["source_mask"]).resolve()
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"missing GOOSE source pair: {image}, {mask}")
        sequence = image.parent.name
        with Image.open(mask) as handle:
            positive = bool(np.any(np.asarray(handle) == leaf_id))
        result.append(LeafRecord(image, mask, sequence, positive))
    if not result:
        raise ValueError("dataset section contains no records")
    return result


def _validate_selection_balance(
    name: str,
    records: list[LeafRecord],
    *,
    foreground_id: int,
    surface_role: bool,
) -> None:
    if not records:
        raise ValueError(f"{name} contains no records")
    if not surface_role:
        if not any(record.positive for record in records) or not any(
            not record.positive for record in records
        ):
            raise ValueError(f"{name} must contain positive and negative frames")
        return
    has_foreground = False
    has_background = False
    for record in records:
        with Image.open(record.mask) as handle:
            values = np.asarray(handle)
        has_foreground = has_foreground or bool(np.any(values == foreground_id))
        has_background = has_background or bool(np.any(values != foreground_id))
        if has_foreground and has_background:
            return
    raise ValueError(f"{name} surface masks must contain foreground and background pixels")


def _dataset_fingerprint(records: Iterable[LeafRecord]) -> tuple[str, list[dict]]:
    rows = []
    for record in records:
        rows.append(
            {
                "image": str(record.image),
                "image_sha256": _sha256(record.image),
                "mask": str(record.mask),
                "mask_sha256": _sha256(record.mask),
                "sequence": record.sequence,
                "positive": record.positive,
            }
        )
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), rows


class GooseLeafSemanticDataset(Dataset):
    def __init__(
        self,
        records: list[LeafRecord],
        *,
        leaf_id: int,
        height: int,
        width: int,
        augment: bool,
    ) -> None:
        self.records = records
        self.leaf_id = leaf_id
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
        with Image.open(record.mask) as handle:
            mask = Image.fromarray(
                (np.asarray(handle) == self.leaf_id).astype(np.uint8), mode="L"
            )
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.80, 1.20))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.80, 1.20))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.80, 1.20))
        image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        mask = mask.resize((self.width, self.height), Image.Resampling.NEAREST)
        image_array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        image_tensor = torch.from_numpy(image_array)
        image_tensor = (image_tensor - self.mean) / self.std
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.uint8).copy()).long()
        return image_tensor, mask_tensor, index


def _dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = logits.softmax(dim=1)[:, 1]
    truth = target.float()
    intersection = (probability * truth).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + truth.sum(dim=(1, 2))
    dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 1.0 - dice.mean()


def _confusion(prediction: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(prediction.size - tp - fp - fn)
    return tp, fp, fn, tn


def _metrics(counts: tuple[int, int, int, int]) -> dict:
    tp, fp, fn, tn = counts
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    nontraversable_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "f1": f1,
        "nontraversable_recall": nontraversable_recall,
    }


def _baseline_metrics_for_sequences(
    baseline: dict, sequences: set[str]
) -> dict:
    counts = np.zeros(4, dtype=np.int64)
    matched = 0
    for row in baseline.get("per_image", []):
        if Path(row["image"]).parent.name not in sequences:
            continue
        counts += np.asarray(
            (int(row["tp"]), int(row["fp"]), int(row["fn"]), int(row["tn"])),
            dtype=np.int64,
        )
        matched += 1
    if matched == 0:
        raise ValueError(f"baseline has no images for sequences: {sorted(sequences)}")
    return {"image_count": matched, **_metrics(tuple(int(value) for value in counts))}


@torch.no_grad()
def _validation_cache(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probabilities: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    truths: list[np.ndarray] = [None] * len(loader.dataset)  # type: ignore[list-item]
    soft_intersection = 0.0
    soft_denominator = 0.0
    for images, targets, indices in loader:
        logits = model(images.to(device, non_blocking=True))["out"]
        probability = logits.softmax(dim=1)[:, 1].cpu().numpy()
        target_numpy = targets.numpy().astype(bool)
        soft_intersection += float((probability * target_numpy).sum())
        soft_denominator += float(probability.sum() + target_numpy.sum())
        for batch_index, record_index in enumerate(indices.tolist()):
            probabilities[record_index] = probability[batch_index]
            truths[record_index] = target_numpy[batch_index]
    soft_dice = (2.0 * soft_intersection + 1.0) / (soft_denominator + 1.0)
    return probabilities, truths, soft_dice


def _threshold_scan(
    probabilities: list[np.ndarray], truths: list[np.ndarray], thresholds: list[float]
) -> list[dict]:
    rows = []
    for threshold in thresholds:
        counts = np.zeros(4, dtype=np.int64)
        for probability, truth in zip(probabilities, truths):
            counts += np.asarray(_confusion(probability >= threshold, truth), dtype=np.int64)
        rows.append({"threshold": threshold, **_metrics(tuple(int(v) for v in counts))})
    return rows


@torch.no_grad()
def _original_resolution_metrics(
    model: nn.Module,
    records: list[LeafRecord],
    *,
    leaf_id: int,
    height: int,
    width: int,
    threshold: float,
    device: torch.device,
    examples: Path,
) -> dict:
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    total = np.zeros(4, dtype=np.int64)
    positive = np.zeros(4, dtype=np.int64)
    negative = np.zeros(4, dtype=np.int64)
    per_image = []
    examples.mkdir(parents=True, exist_ok=True)
    example_indices = set(np.linspace(0, len(records) - 1, min(8, len(records)), dtype=int))
    latencies = []
    for index, record in enumerate(records):
        with Image.open(record.image) as handle:
            original = handle.convert("RGB")
        with Image.open(record.mask) as handle:
            truth = np.asarray(handle) == leaf_id
        resized = original.resize((width, height), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(
            np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        )
        tensor = ((tensor - mean) / std).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        logits = model(tensor)["out"]
        logits = F.interpolate(logits, size=truth.shape, mode="bilinear", align_corners=False)
        probability = logits.softmax(dim=1)[0, 1].cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - started) * 1000.0)
        prediction = probability >= threshold
        counts = np.asarray(_confusion(prediction, truth), dtype=np.int64)
        total += counts
        (positive if record.positive else negative)[:] += counts
        per_image.append(
            {
                "image": str(record.image),
                "sequence": record.sequence,
                "positive": record.positive,
                **_metrics(tuple(int(value) for value in counts)),
            }
        )
        if index in example_indices:
            rgb = np.asarray(original).copy()
            overlay = rgb.copy()
            overlay[prediction] = (255, 80, 30)
            overlay[truth] = np.maximum(overlay[truth], np.asarray([30, 220, 70], dtype=np.uint8))
            blended = (0.55 * rgb + 0.45 * overlay).astype(np.uint8)
            Image.fromarray(blended).save(examples / f"{index:03d}_{record.sequence}.jpg")
    latency_sorted = sorted(latencies)
    return {
        "threshold": threshold,
        "image_count": len(records),
        "positive_frames": sum(record.positive for record in records),
        "negative_frames": sum(not record.positive for record in records),
        "micro": _metrics(tuple(int(value) for value in total)),
        "positive_frames_micro": _metrics(tuple(int(value) for value in positive)),
        "negative_frames_micro": _metrics(tuple(int(value) for value in negative)),
        "latency_ms": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "p95": latency_sorted[min(len(latency_sorted) - 1, math.ceil(0.95 * len(latency_sorted)) - 1)],
            "scope": "RTX 4070 Laptop PyTorch FP32 including output resize; not S100P",
        },
        "per_image": per_image,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an ImageNet-initialized LR-ASPP MobileNetV3 binary leaf-coverage model"
    )
    parser.add_argument(
        "--conversion-report",
        default="data/goose_leaf_yolo_strict/conversion_report.json",
    )
    parser.add_argument(
        "--baseline-report",
        default="output/evaluation/goose_leaf_student_strict_val/conf_003/student_evaluation.json",
    )
    parser.add_argument("--output", default="output/training/goose_leaf_lraspp_v1")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--semantic-role",
        choices=("leaf", "traversable_surface"),
        default="leaf",
        help="Select report semantics; both roles use a binary foreground mask.",
    )
    parser.add_argument("--minimum-traversable-iou", type=float, default=0.50)
    parser.add_argument("--minimum-nontraversable-recall", type=float, default=0.95)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild evaluation/report from an existing best.pt without training.",
    )
    parser.add_argument(
        "--holdout-sequence",
        action="append",
        default=[],
        help=(
            "Remove a validation sequence from epoch/threshold selection and evaluate it "
            "only once after training. Repeat for multiple sequences."
        ),
    )
    args = parser.parse_args()
    surface_role = args.semantic_role == "traversable_surface"
    if args.height <= 0 or args.width <= 0 or args.height % 32 or args.width % 32:
        raise ValueError("height and width must be positive multiples of 32")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch size and patience must be positive")
    if not (
        0.0 < args.minimum_traversable_iou <= 1.0
        and 0.0 < args.minimum_nontraversable_recall <= 1.0
    ):
        raise ValueError("surface metric requirements must be in (0, 1]")

    output = Path(args.output).resolve()
    if output.exists() and not args.report_only:
        raise FileExistsError(f"refusing to overwrite experiment: {output}")
    if args.report_only:
        for required in (output / "best.pt", output / "training_log.jsonl", output / "dataset_lock.json"):
            if not required.is_file():
                raise FileNotFoundError(f"report-only experiment is incomplete: {required}")
    else:
        output.mkdir(parents=True)
    conversion_path = Path(args.conversion_report).resolve()
    conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
    if args.semantic_role == "traversable_surface" and conversion.get("semantic_role") != args.semantic_role:
        raise ValueError("surface training requires a traversable_surface conversion report")
    leaf_id = int(conversion["leaf_id"])
    train_records = _records(conversion["train"], leaf_id)
    all_validation_records = _records(conversion["validation"], leaf_id)
    train_sequences = sorted({record.sequence for record in train_records})
    all_validation_sequences = sorted(
        {record.sequence for record in all_validation_records}
    )
    holdout_sequence_set = set(args.holdout_sequence)
    unknown_holdout = sorted(holdout_sequence_set - set(all_validation_sequences))
    if unknown_holdout:
        raise ValueError(f"unknown holdout sequences: {unknown_holdout}")
    validation_records = [
        record
        for record in all_validation_records
        if record.sequence not in holdout_sequence_set
    ]
    holdout_records = [
        record
        for record in all_validation_records
        if record.sequence in holdout_sequence_set
    ]
    if not validation_records:
        raise ValueError("holdout split leaves no validation-selection records")
    if holdout_sequence_set and not holdout_records:
        raise ValueError("holdout split contains no records")
    if holdout_records:
        for name, records in (
            ("validation selection", validation_records),
            ("holdout", holdout_records),
        ):
            _validate_selection_balance(
                name, records, foreground_id=leaf_id, surface_role=surface_role
            )
    validation_sequences = sorted({record.sequence for record in validation_records})
    holdout_sequences = sorted({record.sequence for record in holdout_records})
    overlap = sorted(set(train_sequences) & set(validation_sequences))
    train_holdout_overlap = sorted(set(train_sequences) & set(holdout_sequences))
    validation_holdout_overlap = sorted(
        set(validation_sequences) & set(holdout_sequences)
    )
    if overlap or train_holdout_overlap or validation_holdout_overlap:
        raise ValueError(
            "sequence leakage: "
            f"train/validation={overlap}, train/holdout={train_holdout_overlap}, "
            f"validation/holdout={validation_holdout_overlap}"
        )
    train_fingerprint, train_sources = _dataset_fingerprint(train_records)
    validation_fingerprint, validation_sources = _dataset_fingerprint(validation_records)
    holdout_fingerprint = None
    holdout_sources: list[dict] = []
    if holdout_records:
        holdout_fingerprint, holdout_sources = _dataset_fingerprint(holdout_records)
    lock_payload = {
                "schema": (
                    "goose-traversable-surface-dataset-lock/1"
                    if args.semantic_role == "traversable_surface"
                    else "goose-leaf-semantic-dataset-lock/2"
                ),
                "semantic_role": args.semantic_role,
                "source_conversion_report": str(conversion_path),
                "source_conversion_report_sha256": _sha256(conversion_path),
                "leaf_id": leaf_id,
                "train_fingerprint": train_fingerprint,
                "validation_fingerprint": validation_fingerprint,
                "holdout_fingerprint": holdout_fingerprint,
                "train_sequences": train_sequences,
                "validation_sequences": validation_sequences,
                "holdout_sequences": holdout_sequences,
                "sequence_overlap": overlap,
                "train_holdout_overlap": train_holdout_overlap,
                "validation_holdout_overlap": validation_holdout_overlap,
                "train": train_sources,
                "validation": validation_sources,
                "holdout": holdout_sources,
    }
    if not surface_role:
        # Keep report-only compatibility with existing leaf experiments.
        lock_payload.pop("semantic_role")
    lock_path = output / "dataset_lock.json"
    if args.report_only:
        if json.loads(lock_path.read_text(encoding="utf-8")) != lock_payload:
            raise ValueError("report-only dataset arguments differ from the saved data lock")
    else:
        lock_path.write_text(
            json.dumps(lock_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("this training experiment requires the configured CUDA environment")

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
        num_workers=0,
        pin_memory=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    foreground_pixels = 0
    total_pixels = 0
    for record in train_records:
        with Image.open(record.mask) as handle:
            mask = np.asarray(handle)
        foreground_pixels += int(np.count_nonzero(mask == leaf_id))
        total_pixels += int(mask.size)
    background_pixels = total_pixels - foreground_pixels
    positive_weight = min(10.0, math.sqrt(background_pixels / max(1, foreground_pixels)))
    class_weights = torch.tensor([1.0, positive_weight], device=device)

    model = lraspp_mobilenet_v3_large(
        weights=None,
        weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,
        num_classes=2,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    log_path = output / "training_log.jsonl"
    training_epochs = 0 if args.report_only else args.epochs
    for epoch in range(1, training_epochs + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        for images, targets, _ in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(images)["out"]
                loss = F.cross_entropy(logits, targets, weight=class_weights) + _dice_loss(
                    logits, targets
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        scheduler.step()
        probabilities, truths, soft_dice = _validation_cache(
            model, validation_loader, device
        )
        fixed = _threshold_scan(probabilities, truths, [0.5])[0]
        # Validation loss is recomputed without augmentation and is the only
        # epoch-selection signal. The later threshold scan remains diagnostic.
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
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "arguments": vars(args),
                "train_fingerprint": train_fingerprint,
                "validation_fingerprint": validation_fingerprint,
            },
            output / "last.pt",
        )
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "arguments": vars(args),
                    "train_fingerprint": train_fingerprint,
                    "validation_fingerprint": validation_fingerprint,
                },
                output / "best.pt",
            )
        else:
            stale_epochs += 1
        if epoch >= 12 and stale_epochs >= args.patience:
            break

    best = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    log_rows = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not log_rows:
        raise ValueError("training log is empty")
    best_epoch = int(best["epoch"])
    selected_epoch_rows = [row for row in log_rows if int(row["epoch"]) == best_epoch]
    if len(selected_epoch_rows) != 1:
        raise ValueError("best checkpoint epoch is not uniquely present in training log")
    best_loss = float(selected_epoch_rows[0]["validation_selection_loss"])
    probabilities, truths, soft_dice = _validation_cache(model, validation_loader, device)
    thresholds = [round(value / 100.0, 2) for value in range(5, 96, 5)]
    scan = _threshold_scan(probabilities, truths, thresholds)
    if args.semantic_role == "traversable_surface":
        eligible = [
            row for row in scan
            if row["iou"] >= args.minimum_traversable_iou
            and row["nontraversable_recall"] >= args.minimum_nontraversable_recall
        ]
        if eligible:
            # Safety constraints are hard gates. Once satisfied, preserve useful
            # cleaning coverage by selecting the strongest balanced operating
            # point rather than maximizing excess conservatism.
            selected = max(
                eligible,
                key=lambda row: (row["f1"], row["iou"], row["recall"], -row["threshold"]),
            )
        else:
            selected = max(
                scan,
                key=lambda row: (
                    min(
                        row["iou"] / args.minimum_traversable_iou,
                        row["nontraversable_recall"] / args.minimum_nontraversable_recall,
                    ),
                    row["f1"],
                    -row["threshold"],
                ),
            )
    else:
        selected = max(scan, key=lambda row: (row["f1"], row["recall"], -row["threshold"]))
    original = _original_resolution_metrics(
        model,
        validation_records,
        leaf_id=leaf_id,
        height=args.height,
        width=args.width,
        threshold=float(selected["threshold"]),
        device=device,
        examples=output / "examples" / "validation_selection",
    )
    holdout_original = None
    if holdout_records:
        holdout_original = _original_resolution_metrics(
            model,
            holdout_records,
            leaf_id=leaf_id,
            height=args.height,
            width=args.width,
            threshold=float(selected["threshold"]),
            device=device,
            examples=output / "examples" / "holdout",
        )

    backbone_file = (
        Path(os.environ["TORCH_HOME"])
        / "hub"
        / "checkpoints"
        / Path(MobileNet_V3_Large_Weights.DEFAULT.url).name
    )
    if surface_role:
        comparison = {
            "baseline": None,
            "candidate_original_resolution_micro": original["micro"],
            "note": "No semantically compatible frozen public surface baseline was available.",
        }
    else:
        baseline_path = Path(args.baseline_report).resolve()
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        validation_baseline = _baseline_metrics_for_sequences(
            baseline, set(validation_sequences)
        )
        holdout_baseline = (
            _baseline_metrics_for_sequences(baseline, set(holdout_sequences))
            if holdout_sequences
            else None
        )
        comparison = {
            "baseline": "strict-sequence YOLO11n-seg at confidence 0.03",
            "baseline_report": str(baseline_path),
            "baseline_report_sha256": _sha256(baseline_path),
            "baseline_original_resolution_micro": validation_baseline,
            "candidate_original_resolution_micro": original["micro"],
            "absolute_f1_change": original["micro"]["f1"] - validation_baseline["f1"],
            "candidate_wins": original["micro"]["f1"] > validation_baseline["f1"],
            "holdout_baseline_original_resolution_micro": (
                holdout_baseline if holdout_baseline else None
            ),
            "holdout_candidate_original_resolution_micro": (
                holdout_original["micro"] if holdout_original else None
            ),
            "holdout_absolute_f1_change": (
                holdout_original["micro"]["f1"] - holdout_baseline["f1"]
                if holdout_original and holdout_baseline else None
            ),
            "holdout_candidate_wins": (
                holdout_original["micro"]["f1"] > holdout_baseline["f1"]
                if holdout_original and holdout_baseline else None
            ),
        }
    report = {
        "schema": (
            "goose-traversable-surface-lraspp-experiment/1"
            if surface_role else "goose-leaf-lraspp-experiment/1"
        ),
        "semantic_role": args.semantic_role,
        "evidence_scope": (
            "public_goose_surface_validation"
            if surface_role
            else (
                "public_goose_sequence_holdout"
                if holdout_records
                else "public_goose_validation_diagnostic"
            )
        ),
        "qualified_for_target_vehicle": False,
        "model": (
            "torchvision LR-ASPP MobileNetV3-Large, nontraversable/traversable"
            if surface_role else "torchvision LR-ASPP MobileNetV3-Large, 2 classes"
        ),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_shape_nchw": [1, 3, args.height, args.width],
        "pretrained_backbone": {
            "weights": str(MobileNet_V3_Large_Weights.DEFAULT),
            "url": MobileNet_V3_Large_Weights.DEFAULT.url,
            "file": str(backbone_file),
            "sha256": _sha256(backbone_file),
        },
        "dataset": {
            "lock": str(output / "dataset_lock.json"),
            "lock_sha256": _sha256(output / "dataset_lock.json"),
            "train_images": len(train_records),
            "validation_images": len(validation_records),
            "holdout_images": len(holdout_records),
            "train_sequences": train_sequences,
            "validation_sequences": validation_sequences,
            "holdout_sequences": holdout_sequences,
            "sequence_overlap": overlap,
            "validation_holdout_overlap": validation_holdout_overlap,
            "foreground_fraction": foreground_pixels / total_pixels,
            "positive_class_weight": positive_weight,
        },
        "training": {
            "requested_epochs": args.epochs,
            "completed_epochs": sum(1 for _ in log_path.open(encoding="utf-8")),
            "best_epoch": best_epoch,
            "best_validation_selection_loss": best_loss,
            "validation_soft_dice": soft_dice,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "best_checkpoint": str(output / "best.pt"),
            "best_checkpoint_sha256": _sha256(output / "best.pt"),
        },
        "resized_validation_threshold_scan": scan,
        "selected_threshold": selected["threshold"],
        "surface_constraints": None if not surface_role else {
            "required": {
                "traversable_iou": args.minimum_traversable_iou,
                "nontraversable_recall": args.minimum_nontraversable_recall,
            },
            "measured": {
                "traversable_iou": selected["iou"],
                "nontraversable_recall": selected["nontraversable_recall"],
            },
            "constraints_met": {
                "traversable_iou": selected["iou"] >= args.minimum_traversable_iou,
                "nontraversable_recall": selected["nontraversable_recall"] >= args.minimum_nontraversable_recall,
            },
        },
        "original_resolution_validation": original,
        "original_resolution_holdout": holdout_original,
        "comparison": comparison,
        "limitations": ([
            "The action-oriented traversable label union is a project policy derived from GOOSE classes, not an official binary task.",
            "GOOSE is public off-road robot imagery, not the target low-mounted sanitation vehicle domain.",
            "This model/report is never qualified for target-vehicle motion, even if its public validation constraints pass.",
            "PyTorch workstation latency is not S100P HBM latency.",
            "Target-vehicle masks, frozen validation/test, HBM INT8 accuracy and concurrent board measurements remain mandatory.",
        ] if surface_role else [
            (
                "The holdout sequences were excluded from epoch and threshold selection, but the split was designed after inspecting only sequence-level positive/negative counts."
                if holdout_records
                else "The same validation set selects the threshold and reports the diagnostic metric; there is no independent public test here."
            ),
            "The official GOOSE ontology places the source class named leaves under Vegetation; it is not the sanitation target of detached fallen leaves on sweepable ground.",
            "This training script produces a semantic-runtime protocol test model and must not promote its output as a sanitation leaf initializer or deployment candidate.",
            "GOOSE is off-road robot imagery, not the target low-mounted sanitation vehicle domain.",
            "PyTorch workstation latency is not S100P HBM latency.",
            "A separate, semantically qualified fallen-leaf or target-vehicle dataset is mandatory before any sanitation leaf candidate can be trained, compiled and evaluated.",
        ]),
    }
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key not in {"resized_validation_threshold_scan", "original_resolution_validation", "original_resolution_holdout"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
