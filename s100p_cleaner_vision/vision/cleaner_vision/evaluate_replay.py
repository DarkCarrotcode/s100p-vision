from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def evaluate(path: Path) -> dict[str, Any]:
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not events:
        raise ValueError("replay file contains no events")
    frame_sequences = [int(event["frame_seq"]) for event in events]
    captures = [int(event["capture_monotonic_ns"]) for event in events]
    publishes = [int(event["publish_monotonic_ns"]) for event in events]
    tracks: dict[str, list[int]] = defaultdict(list)
    detections = []
    for event in events:
        for detection in event["detections"]:
            tracks[str(detection["track_id"])].append(int(event["frame_seq"]))
            detections.append(detection)
    lifetimes = {track_id: len(set(frames)) for track_id, frames in tracks.items()}
    inference = [float(event["timing_ms"]["inference"]) for event in events]
    total = [float(event["timing_ms"]["total"]) for event in events]
    return {
        "schema": "cleaner.vision-replay-evaluation/1.0",
        "input": str(path.resolve()),
        "frames": len(events),
        "detections": len(detections),
        "classes": dict(sorted(Counter(d["class_name"] for d in detections).items())),
        "position_valid": sum(bool(d["position"]["valid"]) for d in detections),
        "sequence_checks": {
            "frame_seq_strictly_increasing": all(b > a for a, b in zip(frame_sequences, frame_sequences[1:])),
            "capture_monotonic_nondecreasing": all(b >= a for a, b in zip(captures, captures[1:])),
            "publish_not_before_capture": all(publish >= capture for capture, publish in zip(captures, publishes)),
        },
        "tracking_descriptive_only": {
            "unique_track_ids": len(tracks),
            "maximum_observed_track_frames": max(lifetimes.values(), default=0),
            "track_lifetime_frames": dict(sorted(lifetimes.items())),
            "warning": "No ground-truth identities are available; these are continuity diagnostics, not tracking accuracy metrics.",
        },
        "timing_ms": {
            "inference_mean": statistics.fmean(inference),
            "inference_p50": percentile(inference, 0.50),
            "inference_p95": percentile(inference, 0.95),
            "inference_p99": percentile(inference, 0.99),
            "total_mean": statistics.fmean(total),
            "total_p50": percentile(total, 0.50),
            "total_p95": percentile(total, 0.95),
            "total_p99": percentile(total, 0.99),
            "scope": "workstation offline replay; not S100P HBM performance",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a cleaner-vision JSONL replay")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = evaluate(Path(args.input))
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

