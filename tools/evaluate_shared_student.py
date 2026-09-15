from __future__ import annotations

import argparse
import json
from pathlib import Path


def _values(metric, class_id: int) -> dict[str, float] | None:
    if metric is None or class_id not in set(map(int, metric.ap_class_index)):
        return None
    index = list(map(int, metric.ap_class_index)).index(class_id)
    precision, recall, map50, map50_95 = metric.class_result(index)
    return {
        "precision": float(precision), "recall": float(recall),
        "map50": float(map50), "map50_95": float(map50_95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a shared segmentation student on explicit independent domains")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--domain", action="append", required=True,
        help="name=dataset.yaml:split, for example taco_test=data.yaml:test",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("Ultralytics is required") from error
    report = {
        "schema": "sanitation-shared-student-evaluation/1",
        "model": str(Path(args.model).resolve()), "image_size": args.image_size,
        "domains": {},
        "selection_policy": "Reject deployment replacement if any required domain or class regresses materially; never select from test.",
        "scope": "Public-domain ablation only. It is neither a target-vehicle accuracy result nor an S100P benchmark.",
    }
    model = YOLO(args.model)
    for specification in args.domain:
        name, location = specification.split("=", 1)
        dataset, split = location.rsplit(":", 1)
        metrics = model.val(
            data=str(Path(dataset).resolve()), split=split, imgsz=args.image_size,
            batch=16, device=args.device, plots=False, save_json=False, verbose=False,
        )
        names = dict(metrics.names)
        report["domains"][name] = {
            "dataset": str(Path(dataset).resolve()), "split": split,
            "box_overall": dict(zip(("precision", "recall", "map50", "map50_95"), map(float, metrics.box.mean_results()))),
            "mask_overall": dict(zip(("precision", "recall", "map50", "map50_95"), map(float, metrics.seg.mean_results()))),
            "classes": {
                names[index]: {"box": _values(metrics.box, index), "mask": _values(metrics.seg, index)}
                for index in sorted(names)
            },
        }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
