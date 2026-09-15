#!/usr/bin/env python3
"""Print raw S100P HBM detections for one image without adapter validation."""

from __future__ import annotations

import argparse
import json

from cleaner_vision.vendor_runtime.detectors import S100PHbmDetector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--class-name", action="append", required=True)
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.6)
    parser.add_argument("--segmentation", action="store_true")
    parser.add_argument("--letterbox-pad-value", type=int, default=114)
    args = parser.parse_args()
    detector = S100PHbmDetector(
        args.model,
        class_names=tuple(args.class_name),
        confidence=args.confidence,
        iou=args.nms_iou,
        segmentation=args.segmentation,
        letterbox_pad_value=args.letterbox_pad_value,
    )
    detections, timing = detector.predict_with_timing(args.image)
    rows = []
    for detection in detections:
        polygon = tuple(detection.polygon)
        rows.append({
            "label": detection.label,
            "score": float(detection.score),
            "bbox_xyxy": [float(value) for value in detection.bbox_xyxy],
            "polygon_points": len(polygon),
            "polygon_extrema": (
                {
                    "min_x": min(float(point[0]) for point in polygon),
                    "max_x": max(float(point[0]) for point in polygon),
                    "min_y": min(float(point[1]) for point in polygon),
                    "max_y": max(float(point[1]) for point in polygon),
                }
                if polygon
                else None
            ),
        })
    print(json.dumps({"timing_ms": timing, "detections": rows}, indent=2))


if __name__ == "__main__":
    main()
