from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.detectors import UltralyticsDetector
from tools.select_detection_threshold import evaluate_threshold, predict, read_ground_truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a pre-frozen detector threshold on one split")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--nms-iou", type=float, default=0.55)
    args = parser.parse_args()

    root = Path(args.dataset_root).resolve()
    detector = UltralyticsDetector(
        args.model,
        confidence=args.confidence,
        iou=args.nms_iou,
        image_size=args.image_size,
    )
    truth = read_ground_truth(root / "images" / args.split, root / "labels" / args.split)
    predictions = predict(detector, root / "images" / args.split)
    result = {
        "model": str(Path(args.model).resolve()),
        "dataset_root": str(root),
        "split": args.split,
        "confidence": args.confidence,
        "iou": args.iou,
        "nms_iou": args.nms_iou,
        "ground_truth_count": len(truth),
        "prediction_count": len(predictions),
        "metrics": evaluate_threshold(truth, predictions, args.confidence, args.iou),
        "warning": "The threshold must be frozen before this split is evaluated.",
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
