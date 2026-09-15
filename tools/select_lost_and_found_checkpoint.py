from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tools.evaluate_lost_and_found_candidate import evaluate, parse_threshold_grid


EXPECTED_NAMES = {0: "road_hazard"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_paths(weights_dir: Path, include_best_last: bool) -> list[Path]:
    paths = sorted(
        weights_dir.glob("epoch*.pt"),
        key=lambda path: int(path.stem.removeprefix("epoch")),
    )
    if include_best_last:
        paths.extend(
            path
            for path in (weights_dir / "best.pt", weights_dir / "last.pt")
            if path.is_file()
        )
    unique = []
    seen_hashes = set()
    for path in paths:
        digest = sha256_file(path)
        if digest not in seen_hashes:
            unique.append(path)
            seen_hashes.add(digest)
    if not unique:
        raise ValueError(f"no checkpoint candidates found in {weights_dir}")
    return unique


def shortlist(rows: list[dict], maximum: int) -> list[dict]:
    if maximum <= 0:
        raise ValueError("shortlist maximum must be positive")
    return sorted(
        rows,
        key=lambda row: (
            float(row["validation_mask"]["map50"]),
            float(row["validation_mask"]["recall"]),
            float(row["validation_mask"]["map50_95"]),
            row["model"],
        ),
        reverse=True,
    )[:maximum]


def select_final(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("component-evaluated shortlist is empty")
    return max(
        rows,
        key=lambda row: (
            float(row["selected"]["components_iou_0_25"]["f1"]),
            float(row["selected"]["components_iou_0_25"]["recall"]),
            float(row["selected"]["pixel"]["iou"]),
            float(row["validation_mask"]["map50"]),
            row["model"],
        ),
    )


def reusable_stage_one_rows(
    report_path: Path,
    dataset: Path,
    conversion_report: Path,
    image_size: int,
    maximum: int,
) -> list[dict]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "lost-and-found-checkpoint-selection/1":
        raise ValueError("reused stage-one report has the wrong schema")
    if report.get("dataset_sha256") != sha256_file(dataset):
        raise ValueError("reused stage-one dataset hash differs")
    if report.get("conversion_report_sha256") != sha256_file(conversion_report):
        raise ValueError("reused stage-one conversion-report hash differs")
    if int(report.get("image_size", -1)) != image_size:
        raise ValueError("reused stage-one image size differs")
    rows = report.get("all_checkpoint_ap")
    if not isinstance(rows, list) or not rows:
        raise ValueError("reused stage-one report contains no checkpoint AP rows")
    for row in rows:
        model = Path(row["model"])
        if not model.is_file() or sha256_file(model) != row.get("model_sha256"):
            raise ValueError(f"reused checkpoint changed: {model}")
    return shortlist(rows, maximum)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Two-stage validation-only checkpoint selection for LostAndFound road hazards."
    )
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--conversion-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shortlist", type=int, default=8)
    parser.add_argument("--threshold-grid", default="0.05:0.90:0.05")
    parser.add_argument("--include-best-last", action="store_true")
    parser.add_argument(
        "--reuse-stage-one",
        type=Path,
        help="Hash-validate and reuse AP rows from a prior selection while rerunning components safely",
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint selection: {output}")
    all_rows = []
    if args.reuse_stage_one is not None:
        preliminary = json.loads(args.reuse_stage_one.read_text(encoding="utf-8"))
        shortlisted = reusable_stage_one_rows(
            args.reuse_stage_one.resolve(),
            args.dataset.resolve(),
            args.conversion_report.resolve(),
            args.image_size,
            args.shortlist,
        )
        all_rows = preliminary["all_checkpoint_ap"]
    else:
        for path in checkpoint_paths(args.weights_dir.resolve(), args.include_best_last):
            model = YOLO(str(path))
            names = {int(key): str(value) for key, value in model.names.items()}
            if names != EXPECTED_NAMES:
                raise ValueError(f"checkpoint classes must be {EXPECTED_NAMES}, got {names}")
            metrics = model.val(
                data=str(args.dataset.resolve()),
                split="val",
                imgsz=args.image_size,
                rect=True,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                conf=0.001,
                iou=0.6,
                max_det=1000,
                plots=False,
                save_json=False,
                verbose=False,
                project=str(output.parent / f"{output.stem}_ap_runs"),
                name=path.stem,
                exist_ok=True,
            )
            precision, recall, map50, map50_95 = map(float, metrics.seg.mean_results())
            row = {
                "model": str(path.resolve()),
                "model_sha256": sha256_file(path),
                "validation_mask": {
                    "precision": precision,
                    "recall": recall,
                    "map50": map50,
                    "map50_95": map50_95,
                },
            }
            all_rows.append(row)
            print(json.dumps({"ap_evaluated": path.name, **row["validation_mask"]}))
        shortlisted = shortlist(all_rows, args.shortlist)
    thresholds = parse_threshold_grid(args.threshold_grid)
    component_rows = []
    evaluation_root = output.parent / f"{output.stem}_component_runs"
    for row in shortlisted:
        model_path = Path(row["model"])
        candidate = evaluate(
            model_path,
            args.conversion_report,
            evaluation_root / model_path.stem,
            split="val",
            thresholds=thresholds,
            image_size=args.image_size,
            batch=1,
            device=args.device,
            workers=args.workers,
        )
        component_row = {
            **row,
            "evaluation_report": str((evaluation_root / model_path.stem / "report.json").resolve()),
            "evaluation_report_sha256": sha256_file(
                evaluation_root / model_path.stem / "report.json"
            ),
            "selected": candidate["selected"],
        }
        component_rows.append(component_row)
        print(
            json.dumps(
                {
                    "component_evaluated": model_path.name,
                    "threshold": candidate["selected"]["threshold"],
                    "component_f1_iou025": candidate["selected"]["components_iou_0_25"]["f1"],
                }
            )
        )
    selected = select_final(component_rows)
    report = {
        "schema": "lost-and-found-checkpoint-selection/1",
        "selection_split": "derived sequence-independent validation only",
        "selection_rule": (
            "shortlist at most N checkpoints by validation mask mAP50/recall/mAP50-95, "
            "then select by one-to-one component F1 at IoU>=0.25, component recall, pixel IoU, "
            "mask mAP50. Official test remains unopened."
        ),
        "shortlist_maximum": args.shortlist,
        "threshold_grid": thresholds,
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "conversion_report": str(args.conversion_report.resolve()),
        "conversion_report_sha256": sha256_file(args.conversion_report),
        "image_size": args.image_size,
        "rectangular_batches": True,
        "component_evaluation_batch_size": 1,
        "stage_one_reused_from": (
            str(args.reuse_stage_one.resolve()) if args.reuse_stage_one is not None else None
        ),
        "stage_one_reused_from_sha256": (
            sha256_file(args.reuse_stage_one) if args.reuse_stage_one is not None else None
        ),
        "selected_model": selected["model"],
        "selected_model_sha256": selected["model_sha256"],
        "selected_threshold": selected["selected"]["threshold"],
        "selected_metrics": selected["selected"],
        "all_checkpoint_ap": all_rows,
        "component_shortlist": component_rows,
        "commercial_training_or_deployment_eligible": False,
        "target_vehicle_deployment_eligible": False,
        "motion_authorized": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "selected_model": report["selected_model"],
                "selected_threshold": report["selected_threshold"],
                "selected_metrics": report["selected_metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
