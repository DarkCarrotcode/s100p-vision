from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.surface_inference import OnnxTraversableSurfaceModel


MATERIALS = {
    0: "asphalt",
    1: "concrete",
    2: "metal",
    3: "road_marking",
    4: "fabric_leather",
    5: "glass",
    6: "plaster",
    7: "plastic",
    8: "rubber",
    9: "sand",
    10: "gravel",
    11: "ceramic",
    12: "cobblestone",
    13: "brick",
    14: "grass",
    15: "wood",
    16: "leaf",
    17: "water",
    18: "human_body",
    19: "sky",
}
HARDSCAPE_IDS = frozenset({0, 1, 3, 12, 13})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion(prediction: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(prediction.size - tp - fp - fn)
    return tp, fp, fn, tn


def metrics(counts: tuple[int, int, int, int]) -> dict:
    tp, fp, fn, tn = counts
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    negative_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "f1": f1,
        "non_hardscape_recall": negative_recall,
        "balanced_accuracy": (recall + negative_recall) / 2.0,
    }


def sum_counts(rows: list[dict]) -> tuple[int, int, int, int]:
    return tuple(
        sum(int(row["counts"][key]) for row in rows)
        for key in ("tp", "fp", "fn", "tn")
    )  # type: ignore[return-value]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot take percentile of an empty sequence")
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _binary_panel(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    overlay = np.zeros_like(base)
    overlay[:] = color
    alpha = np.where(mask[..., None], 0.55, 0.0)
    result = base * (1.0 - alpha) + overlay * alpha
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def contact_sheet(rows: list[dict], output: Path, maximum_rows: int = 12) -> None:
    chosen = []
    for split in ("train", "val", "test"):
        candidates = [row for row in rows if row["split"] == split]
        wanted = max(1, maximum_rows // 3)
        for index in range(wanted):
            position = round(index * (len(candidates) - 1) / max(1, wanted - 1))
            chosen.append(candidates[position])
    width, panel_height, label_height = 320, 220, 22
    sheet = Image.new("RGB", (width * 3, (panel_height + label_height) * len(chosen)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, row in enumerate(chosen):
        with Image.open(row["rgb_path"]) as handle:
            image = handle.convert("RGB").crop((row["crop_left_pixels"], 0, handle.width, handle.height))
        with Image.open(row["gt_path"]) as handle:
            gt = np.asarray(handle)[..., row["crop_left_pixels"]:]
        probability = np.load(row["probability_path"])
        prediction = probability >= row["threshold"]
        truth = np.isin(gt, list(HARDSCAPE_IDS))
        resized_image = image.resize((width, panel_height), Image.Resampling.BILINEAR)
        truth_panel = _binary_panel(image, truth, (0, 215, 255)).resize(
            (width, panel_height), Image.Resampling.BILINEAR
        )
        prediction_panel = _binary_panel(image, prediction, (255, 90, 0)).resize(
            (width, panel_height), Image.Resampling.BILINEAR
        )
        y = row_index * (panel_height + label_height)
        for column, panel in enumerate((resized_image, truth_panel, prediction_panel)):
            sheet.paste(panel, (column * width, y + label_height))
        draw.text((4, y + 4), f"{row['split']} {row['image_id']} | RGB", fill="black")
        draw.text((width + 4, y + 4), "GT proxy: conservative hardscape (cyan)", fill="black")
        draw.text((2 * width + 4, y + 4), "Frozen model prediction (orange)", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frozen-threshold cross-dataset diagnostic of strict hardscape context on MCubeS"
    )
    parser.add_argument("--subset", required=True, type=Path)
    parser.add_argument("--extraction-report", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--contact-sheet", required=True, type=Path)
    parser.add_argument("--probability-dir", required=True, type=Path)
    parser.add_argument("--crop-left-pixels", type=int, default=192)
    parser.add_argument(
        "--cleaning-roi-top-fraction",
        type=float,
        default=0.45,
        help="Top of an image-bottom diagnostic ROI; this is not a geometric ground-plane label",
    )
    args = parser.parse_args()

    subset = args.subset.resolve()
    extraction_path = args.extraction_report.resolve()
    extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
    if extraction.get("schema") != "mcubes-selective-audit-extraction/1":
        raise ValueError("unsupported MCubeS extraction report")
    if extraction.get("complete") is not True:
        raise ValueError("MCubeS extraction is incomplete")
    if extraction.get("source", {}).get("full_archive_downloaded") is not False:
        raise ValueError("audit provenance must explicitly record selective extraction")
    if args.crop_left_pixels < 0:
        raise ValueError("--crop-left-pixels cannot be negative")
    if not 0.0 <= args.cleaning_roi_top_fraction < 1.0:
        raise ValueError("--cleaning-roi-top-fraction must be in [0,1)")

    record_lookup = {
        (row["split"], row["image_id"], row["kind"]): row
        for row in extraction["records"]
    }
    selected = extraction["selection"]["selected_by_split"]
    for split, ids in selected.items():
        for image_id in ids:
            for kind in ("rgb", "gt"):
                record = record_lookup[(split, image_id, kind)]
                path = subset / split / image_id / f"{kind}.png"
                if not path.is_file() or path.stat().st_size != record["size_bytes"]:
                    raise ValueError(f"missing or size-changed extracted file: {path}")
                if sha256_file(path) != record["sha256"]:
                    raise ValueError(f"hash-changed extracted file: {path}")

    model = OnnxTraversableSurfaceModel(str(args.model), str(args.verification))
    probability_dir = args.probability_dir.resolve()
    probability_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    class_counts = {material_id: [0, 0] for material_id in MATERIALS}
    class_counts_roi = {material_id: [0, 0] for material_id in MATERIALS}
    for split in ("train", "val", "test"):
        for image_id in selected[split]:
            rgb = subset / split / image_id / "rgb.png"
            gt_path = subset / split / image_id / "gt.png"
            with Image.open(rgb) as image_handle, Image.open(gt_path) as gt_handle:
                if gt_handle.mode != "L":
                    raise ValueError(f"MCubeS GT must be single-channel label IDs: {gt_path}")
                if image_handle.size != gt_handle.size:
                    raise ValueError(f"MCubeS RGB/GT dimensions differ: {image_id}")
                if args.crop_left_pixels >= image_handle.width:
                    raise ValueError("left crop removes the entire MCubeS frame")
                gt = np.asarray(gt_handle)[:, args.crop_left_pixels:].copy()
            unexpected = sorted(set(np.unique(gt).tolist()) - set(MATERIALS))
            if unexpected:
                raise ValueError(f"unexpected MCubeS material ids: {unexpected}")
            prediction = model.predict(str(rgb))
            probability = prediction.probability[:, args.crop_left_pixels:]
            predicted = probability >= model.threshold
            truth = np.isin(gt, list(HARDSCAPE_IDS))
            row_metrics = metrics(confusion(predicted, truth))
            roi_top = int(round(truth.shape[0] * args.cleaning_roi_top_fraction))
            roi_metrics = metrics(confusion(predicted[roi_top:], truth[roi_top:]))
            probability_path = probability_dir / f"{split}_{image_id}.npy"
            np.save(probability_path, probability.astype(np.float16))
            for material_id in MATERIALS:
                material = gt == material_id
                class_counts[material_id][0] += int(np.count_nonzero(material))
                class_counts[material_id][1] += int(np.count_nonzero(predicted & material))
                roi_material = material[roi_top:]
                class_counts_roi[material_id][0] += int(np.count_nonzero(roi_material))
                class_counts_roi[material_id][1] += int(
                    np.count_nonzero(predicted[roi_top:] & roi_material)
                )
            rows.append({
                "split": split,
                "image_id": image_id,
                "rgb_path": str(rgb.resolve()),
                "rgb_sha256": sha256_file(rgb),
                "gt_path": str(gt_path.resolve()),
                "gt_sha256": sha256_file(gt_path),
                "probability_path": str(probability_path),
                "probability_sha256": sha256_file(probability_path),
                "threshold": model.threshold,
                "crop_left_pixels": args.crop_left_pixels,
                "truth_hardscape_fraction": float(truth.mean()),
                "predicted_hardscape_fraction": float(predicted.mean()),
                "inference_ms_host_onnxruntime_cpu": prediction.provenance["inference_ms"],
                "cleaning_relevance_roi": {
                    "top_fraction": args.cleaning_roi_top_fraction,
                    "top_pixel": roi_top,
                    **roi_metrics,
                },
                **row_metrics,
            })

    aggregate = metrics(sum_counts(rows))
    roi_rows = [row["cleaning_relevance_roi"] for row in rows]
    roi_aggregate = metrics(sum_counts(roi_rows))
    by_split = {
        split: metrics(sum_counts([row for row in rows if row["split"] == split]))
        for split in ("train", "val", "test")
    }
    roi_by_split = {
        split: metrics(sum_counts([
            row["cleaning_relevance_roi"] for row in rows if row["split"] == split
        ]))
        for split in ("train", "val", "test")
    }
    by_material = {}
    for material_id, name in MATERIALS.items():
        pixels, predicted_pixels = class_counts[material_id]
        roi_pixels, roi_predicted_pixels = class_counts_roi[material_id]
        by_material[str(material_id)] = {
            "name": name,
            "proxy_hardscape": material_id in HARDSCAPE_IDS,
            "pixels": pixels,
            "predicted_hardscape_pixels": predicted_pixels,
            "predicted_hardscape_fraction": predicted_pixels / pixels if pixels else None,
            "bottom_roi_pixels": roi_pixels,
            "bottom_roi_predicted_hardscape_pixels": roi_predicted_pixels,
            "bottom_roi_predicted_hardscape_fraction": (
                roi_predicted_pixels / roi_pixels if roi_pixels else None
            ),
        }
    timings = [row["inference_ms_host_onnxruntime_cpu"] for row in rows]
    report = {
        "schema": "mcubes-hardscape-cross-dataset-diagnostic/1",
        "created_from_frozen_model_without_threshold_tuning": True,
        "scope": "public cross-dataset diagnostic only",
        "decision": "not_a_replacement_and_not_target_vehicle_qualified",
        "model": model.runtime_contract(),
        "source": {
            "dataset": "MCubeS",
            "official_repository": "https://github.com/kyotovision-public/multimodal-material-segmentation",
            "audited_repository_commit": "7790ba065f40f2d94fc4532448e8ddeee2a5c76b",
            "repository_license": "MIT",
            "repository_license_sha256": "cbe56ad93cc2f96b50cfa525c6c1bdb0d025737474a01aff1d913f42484af870",
            "extraction_report": str(extraction_path),
            "extraction_report_sha256": sha256_file(extraction_path),
            "selected_frames": len(rows),
            "official_splits": {split: len(selected[split]) for split in selected},
            "full_archive_downloaded": False,
        },
        "evaluation_contract": {
            "gt_format_verified": "single-channel uint8 material IDs 0..19",
            "official_loader_alignment": f"crop first {args.crop_left_pixels} image columns",
            "positive_material_ids": sorted(HARDSCAPE_IDS),
            "positive_material_names": [MATERIALS[value] for value in sorted(HARDSCAPE_IDS)],
            "excluded_ambiguous_material_ids": {
                "2": "metal has no spatial-role annotation (e.g. drain/manhole versus obstacle)",
                "9": "sand is not assumed safely sweepable hardscape",
                "10": "gravel is not assumed safely sweepable hardscape",
                "11": "ceramic has no spatial-role annotation",
            },
            "threshold_source": "frozen ONNX verification report",
            "threshold": model.threshold,
            "cleaning_relevance_roi": {
                "definition": "image rows at or below the configured fraction",
                "top_fraction": args.cleaning_roi_top_fraction,
                "purpose": "reduce obvious sky/facade dominance for a separate diagnostic",
                "is_geometric_ground_plane_truth": False,
            },
        },
        "metrics": {
            "aggregate_pixel": aggregate,
            "by_official_split_pixel": by_split,
            "bottom_cleaning_relevance_roi_pixel": roi_aggregate,
            "bottom_cleaning_relevance_roi_by_split_pixel": roi_by_split,
            "by_material": by_material,
            "host_onnxruntime_cpu_inference_ms": {
                "count": len(timings),
                "median": statistics.median(timings),
                "p95": percentile(timings, 0.95),
                "maximum": max(timings),
                "not_s100p_latency": True,
            },
        },
        "semantic_limitations": [
            "MCubeS labels material, not traversability, sweepability, curb topology, or obstacle height.",
            "Concrete and brick on walls/facades share a material ID with ground hardscape, so this proxy cannot authorize motion.",
            "The image-bottom ROI reduces but cannot eliminate facades, curbs, objects, and perspective bias; it is not a calibrated ground-plane projection.",
            "The official MCubeS leaf example is foliage/tree canopy, not verified fallen-leaf litter; ID 16 is therefore only a non-hardscape diagnostic here.",
            "The 24-frame subset is deterministic and split-stratified but is not the complete 500-frame dataset.",
            "Host ONNX Runtime CPU latency does not predict S100P HBM latency or concurrency with Qwen and SenseVoice.",
        ],
        "qualification": {
            "public_cross_dataset_diagnostic": True,
            "target_vehicle_accuracy": False,
            "hbm_compiled": False,
            "int8_accuracy": False,
            "s100p_qwen_sensevoice_concurrency": False,
            "map_cleaning_target_authorized": False,
            "motion_authorized": False,
        },
        "per_image": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    contact_sheet(rows, args.contact_sheet.resolve(), maximum_rows=len(rows))
    print(json.dumps({
        "frames": len(rows),
        "threshold": model.threshold,
        "aggregate": aggregate,
        "host_cpu_ms": report["metrics"]["host_onnxruntime_cpu_inference_ms"],
        "report": str(args.output.resolve()),
        "contact_sheet": str(args.contact_sheet.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
