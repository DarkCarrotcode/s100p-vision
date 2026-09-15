from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from sanitation_vision.detectors import UltralyticsDetector
from sanitation_vision.evaluation import bbox_iou


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare exported detector predictions with the source PyTorch model")
    parser.add_argument("--pytorch", required=True)
    parser.add_argument("--exported", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--match-iou", type=float, default=0.95)
    parser.add_argument(
        "--class-count", type=int, default=1,
        help="Number of class-score channels after the first four box channels",
    )
    args = parser.parse_args()

    images = sorted(
        path for path in Path(args.images).resolve().rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )[: args.limit]
    if not images:
        raise SystemExit("No comparison images found")

    # First compare the raw network tensors. This is the authoritative export
    # check; NMS can legitimately choose a neighbouring box when two logits
    # are almost tied around the operating threshold.
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    torch.manual_seed(7)
    tensor = torch.rand(1, 3, args.image_size, args.image_size)
    torch_model = YOLO(args.pytorch).model.float().eval().cpu()
    with torch.no_grad():
        primary_output = torch_model(tensor)[0]
    if isinstance(primary_output, torch.Tensor):
        raw_pytorch_outputs = [primary_output.detach().numpy()]
    elif isinstance(primary_output, (tuple, list)):
        raw_pytorch_outputs = [
            item.detach().numpy() for item in primary_output
            if isinstance(item, torch.Tensor)
        ]
    else:
        raise SystemExit(f"Unsupported PyTorch primary output: {type(primary_output)!r}")
    session = ort.InferenceSession(args.exported, providers=["CPUExecutionProvider"])
    raw_exported_outputs = session.run(None, {session.get_inputs()[0].name: tensor.numpy()})
    output_checks = []
    for index, (raw_pytorch, raw_exported) in enumerate(zip(raw_pytorch_outputs, raw_exported_outputs)):
        same_shape = raw_pytorch.shape == raw_exported.shape
        raw_delta = np.abs(raw_pytorch - raw_exported) if same_shape else np.asarray([np.inf])
        output_checks.append({
            "index": index,
            "shape_pytorch": list(raw_pytorch.shape),
            "shape_exported": list(raw_exported.shape),
            "mean_absolute_error": float(raw_delta.mean()),
            "max_absolute_error": float(raw_delta.max()),
            "passed": bool(same_shape and raw_delta.mean() < 1e-4),
        })
    output_count_matches = len(raw_pytorch_outputs) == len(raw_exported_outputs)
    detection_pytorch = raw_pytorch_outputs[0]
    detection_exported = raw_exported_outputs[0]
    score_stop = 4 + args.class_count
    raw_scores = np.abs(
        detection_pytorch[:, 4:score_stop] - detection_exported[:, 4:score_stop]
    )
    raw_check = {
        "pytorch_output_count": len(raw_pytorch_outputs),
        "exported_output_count": len(raw_exported_outputs),
        "output_count_matches": output_count_matches,
        "outputs": output_checks,
        "max_score_absolute_error": float(raw_scores.max()),
        "passed": bool(
            output_count_matches
            and all(item["passed"] for item in output_checks)
            and raw_scores.max() < 1e-5
        ),
    }

    reference = UltralyticsDetector(args.pytorch, confidence=args.confidence, image_size=args.image_size)
    candidate = UltralyticsDetector(args.exported, confidence=args.confidence, image_size=args.image_size)
    reference_count = 0
    candidate_count = 0
    matched = 0
    score_errors: list[float] = []
    ious: list[float] = []
    per_image: list[dict] = []
    for image in images:
        expected = reference.predict(str(image))
        actual = candidate.predict(str(image))
        reference_count += len(expected)
        candidate_count += len(actual)
        used: set[int] = set()
        image_matches = 0
        for item in expected:
            options = [
                (bbox_iou(item.bbox_xyxy, other.bbox_xyxy), index)
                for index, other in enumerate(actual)
                if index not in used and item.label == other.label
            ]
            best_iou, best_index = max(options, default=(0.0, -1))
            if best_iou < args.match_iou:
                continue
            used.add(best_index)
            image_matches += 1
            matched += 1
            ious.append(best_iou)
            score_errors.append(abs(item.score - actual[best_index].score))
        per_image.append({
            "image": str(image),
            "pytorch": len(expected),
            "exported": len(actual),
            "matched": image_matches,
        })

    denominator = max(reference_count, candidate_count, 1)
    summary = {
        "source_model": str(Path(args.pytorch).resolve()),
        "exported_model": str(Path(args.exported).resolve()),
        "image_count": len(images),
        "confidence": args.confidence,
        "match_iou": args.match_iou,
        "raw_tensor_check": raw_check,
        "pytorch_detections": reference_count,
        "exported_detections": candidate_count,
        "matched_detections": matched,
        "agreement": matched / denominator,
        "mean_matched_iou": statistics.fmean(ious) if ious else 0.0,
        "max_score_absolute_error": max(score_errors, default=0.0),
        "mean_score_absolute_error": statistics.fmean(score_errors) if score_errors else 0.0,
        "per_image": per_image,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not raw_check["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
