from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


IMAGE_SCHEMA = "sanitation-target-capture/1"
FINGERPRINT_SCHEMA = "sanitation-target-capture-fingerprint/2"


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(frames: list[dict[str, Any]]) -> str:
    """Fingerprint image content, split and independent-capture provenance."""
    rows = []
    for item in sorted(frames, key=lambda row: str(row["image_id"])):
        rows.append(
            {
                "image_id": str(item["image_id"]),
                "sha256": str(item["sha256"]),
                "capture_group": str(item.get("capture_group", "")),
                "capture_session": str(item.get("capture_session", "")),
                "capture_route": str(item.get("capture_route", "")),
                "camera_id": str(item.get("camera_id", "")),
                "source_video_sha256": str(item.get("source_video_sha256", "")),
                "split": str(item.get("split", "unassigned")),
                "conditions": sorted(str(value) for value in item.get("conditions", [])),
            }
        )
    encoded = json.dumps(
        rows,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def safe_name(value: str) -> str:
    result = re.sub(r"[^0-9A-Za-z._-]+", "_", value.strip()).strip("._-")
    if not result:
        raise ValueError("capture identifiers must contain at least one safe character")
    return result


def resolve_video_conditions(
    video: Path,
    capture_group: str,
    default: list[str],
    condition_map: dict[str, Any],
) -> list[str]:
    """Resolve per-video tags without making every frame inherit every run condition."""
    value: Any = None
    for key in (str(video), video.name, video.stem, capture_group):
        if key in condition_map:
            value = condition_map[key]
            break
    if value is None:
        return list(default)
    if isinstance(value, str):
        result = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, list):
        result = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError(f"condition-map entry for {video.name} must be a string or list")
    return sorted(set(result)) or ["unknown"]


def stable_group_split(
    capture_group: str,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> str:
    if not 0.0 <= train_ratio <= 1.0 or not 0.0 <= val_ratio <= 1.0:
        raise ValueError("split ratios must be in [0, 1]")
    if train_ratio + val_ratio > 1.0:
        raise ValueError("train_ratio + val_ratio must not exceed 1")
    digest = hashlib.sha256(f"{seed}:{capture_group}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(2**64)
    if bucket < train_ratio:
        return "train"
    if bucket < train_ratio + val_ratio:
        return "val"
    return "test"


def frame_novelty(previous: np.ndarray | None, current: np.ndarray) -> float:
    if previous is None:
        return 1.0
    if previous.shape != current.shape:
        raise ValueError("novelty thumbnails must have identical shapes")
    return float(np.mean(np.abs(current.astype(np.float32) - previous.astype(np.float32))) / 255.0)


def select_temporal_candidates(candidates: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    """Keep temporal coverage while preferring informative frames in each bin."""
    if maximum <= 0:
        raise ValueError("maximum must be positive")
    if len(candidates) <= maximum:
        return list(candidates)
    selected: list[dict[str, Any]] = []
    for bin_index in range(maximum):
        start = math.floor(bin_index * len(candidates) / maximum)
        end = math.floor((bin_index + 1) * len(candidates) / maximum)
        window = candidates[start:max(start + 1, end)]
        selected.append(max(window, key=lambda item: (item["selection_score"], -item["frame_index"])))
    return sorted(selected, key=lambda item: item["frame_index"])


def _quality(gray: np.ndarray, cv2: Any, blur_threshold: float) -> dict[str, Any]:
    brightness = float(gray.mean())
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    flags: list[str] = []
    if brightness < 45.0:
        flags.append("dark")
    if brightness > 215.0:
        flags.append("overexposed")
    if blur_variance < blur_threshold:
        flags.append("blurred")
    exposure_quality = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
    focus_quality = min(1.0, math.log1p(blur_variance) / math.log(1001.0))
    return {
        "brightness_mean": brightness,
        "laplacian_variance": blur_variance,
        "quality_flags": flags,
        "quality_score": 0.65 * exposure_quality + 0.35 * focus_quality,
    }


def _probe_candidates(
    video: Path,
    *,
    candidate_fps: float,
    min_gap_s: float,
    max_gap_s: float,
    novelty_threshold: float,
    blur_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required to extract target-vehicle video") from error

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0.0:
        capture.release()
        raise RuntimeError(f"video reports invalid FPS: {fps}")
    step = max(1, int(round(fps / candidate_fps)))
    previous_thumbnail: np.ndarray | None = None
    last_accepted_s = -float("inf")
    candidates: list[dict[str, Any]] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step:
            index += 1
            continue
        timestamp_s = index / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumbnail = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
        novelty = frame_novelty(previous_thumbnail, thumbnail)
        previous_thumbnail = thumbnail
        elapsed = timestamp_s - last_accepted_s
        accept = not candidates or elapsed >= max_gap_s or (
            elapsed >= min_gap_s and novelty >= novelty_threshold
        )
        if accept:
            quality = _quality(gray, cv2, blur_threshold)
            # Novel views dominate. Some hard-condition bonus deliberately keeps
            # dark/blurred cases for robustness review instead of silently hiding them.
            hard_bonus = 0.08 if quality["quality_flags"] else 0.0
            candidates.append(
                {
                    "frame_index": index,
                    "timestamp_s": timestamp_s,
                    "novelty": novelty,
                    "selection_score": 0.75 * novelty + 0.17 * quality["quality_score"] + hard_bonus,
                    **quality,
                }
            )
            last_accepted_s = timestamp_s
        index += 1
    capture.release()
    return (
        {
            "fps": fps,
            "reported_frame_count": frame_count,
            "decoded_frame_count": index,
            "width": width,
            "height": height,
            "candidate_stride_frames": step,
        },
        candidates,
    )


def _write_selected_frames(
    video: Path,
    selected: list[dict[str, Any]],
    destination: Path,
    *,
    group: str,
    jpeg_quality: int,
) -> list[dict[str, Any]]:
    import cv2

    destination.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    written: list[dict[str, Any]] = []
    for candidate in selected:
        frame_index = int(candidate["frame_index"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"cannot seek/decode frame {frame_index} in {video}")
        filename = f"{group}__f{frame_index:09d}__t{round(candidate['timestamp_s'] * 1000):012d}.jpg"
        output = destination / filename
        if not cv2.imwrite(str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            capture.release()
            raise RuntimeError(f"cannot write extracted frame: {output}")
        written.append({**candidate, "filename": filename, "sha256": sha256_file(output)})
    capture.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract traceable, group-safe target-vehicle keyframes from video"
    )
    parser.add_argument("--video", action="append", required=True, help="Repeat for each capture video")
    parser.add_argument("--output", required=True)
    parser.add_argument("--session", required=True, help="Capture date/session; shared by videos from one run")
    parser.add_argument("--route", required=True, help="Route/site identifier")
    parser.add_argument("--camera-id", default="front")
    parser.add_argument("--conditions", default="unknown", help="Comma-separated weather/light/surface tags")
    parser.add_argument(
        "--condition-map",
        help="Optional JSON mapping absolute path, filename, stem or capture_group to per-video condition tags",
    )
    parser.add_argument("--candidate-fps", type=float, default=5.0)
    parser.add_argument("--min-gap-s", type=float, default=0.20)
    parser.add_argument("--max-gap-s", type=float, default=2.0)
    parser.add_argument("--novelty-threshold", type=float, default=0.035)
    parser.add_argument("--blur-threshold", type=float, default=55.0)
    parser.add_argument("--max-frames-per-video", type=int, default=500)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--split-policy", choices=("unassigned", "group-hash"), default="unassigned")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    if args.candidate_fps <= 0 or args.min_gap_s < 0 or args.max_gap_s < args.min_gap_s:
        raise SystemExit("candidate-fps must be positive and max-gap-s >= min-gap-s >= 0")
    if not 1 <= args.jpeg_quality <= 100 or args.max_frames_per_video <= 0:
        raise SystemExit("jpeg-quality must be 1..100 and max-frames-per-video must be positive")
    output = Path(args.output).resolve()
    manifest_path = output / "dataset_manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite an existing capture manifest: {manifest_path}")
    frame_root = output / "frames"
    videos = [Path(value).resolve() for value in args.video]
    missing = [str(path) for path in videos if not path.is_file()]
    if missing:
        raise SystemExit(f"Missing video(s): {missing}")

    session = safe_name(args.session)
    route = safe_name(args.route)
    camera_id = safe_name(args.camera_id)
    default_conditions = [value.strip() for value in args.conditions.split(",") if value.strip()]
    condition_map: dict[str, Any] = {}
    if args.condition_map:
        loaded = json.loads(Path(args.condition_map).resolve().read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise SystemExit("condition-map must be a JSON object")
        condition_map = loaded
    all_frames: list[dict[str, Any]] = []
    video_reports: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for video in videos:
        stem = safe_name(video.stem)
        group = safe_name(f"{session}__{route}__{camera_id}__{stem}")
        if group in seen_groups:
            raise SystemExit(f"Capture group collision for video stem: {video}")
        seen_groups.add(group)
        video_conditions = resolve_video_conditions(video, group, default_conditions, condition_map)
        source_hash = sha256_file(video)
        probe, candidates = _probe_candidates(
            video,
            candidate_fps=args.candidate_fps,
            min_gap_s=args.min_gap_s,
            max_gap_s=args.max_gap_s,
            novelty_threshold=args.novelty_threshold,
            blur_threshold=args.blur_threshold,
        )
        selected = select_temporal_candidates(candidates, args.max_frames_per_video)
        written = _write_selected_frames(
            video, selected, frame_root / group,
            group=group, jpeg_quality=args.jpeg_quality,
        )
        split = (
            stable_group_split(
                group, seed=args.seed, train_ratio=args.train_ratio, val_ratio=args.val_ratio
            )
            if args.split_policy == "group-hash"
            else "unassigned"
        )
        for item in written:
            relative = (Path("frames") / group / item.pop("filename")).as_posix()
            image_id = hashlib.sha256(f"{source_hash}:{item['frame_index']}".encode()).hexdigest()[:20]
            all_frames.append(
                {
                    "image_id": image_id,
                    "image": relative,
                    "capture_group": group,
                    "capture_session": session,
                    "capture_route": route,
                    "camera_id": camera_id,
                    "split": split,
                    "conditions": video_conditions,
                    "source_video_sha256": source_hash,
                    "width": probe["width"],
                    "height": probe["height"],
                    **item,
                }
            )
        video_reports.append(
            {
                "source": str(video),
                "source_sha256": source_hash,
                "capture_group": group,
                "capture_session": session,
                "capture_route": route,
                "camera_id": camera_id,
                "split": split,
                "conditions": video_conditions,
                **probe,
                "candidate_count": len(candidates),
                "selected_count": len(written),
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    conditions = sorted({value for frame in all_frames for value in frame.get("conditions", [])})
    fingerprint = dataset_fingerprint(all_frames)
    manifest = {
        "schema": IMAGE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "capture": {
            "session": args.session,
            "route": args.route,
            "camera_id": args.camera_id,
            "conditions": conditions,
        },
        "split_policy": {
            "name": args.split_policy,
            "seed": args.seed,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "invariant": "every capture_group belongs to exactly one split; never split adjacent frames",
        },
        "selection": {
            "candidate_fps": args.candidate_fps,
            "min_gap_s": args.min_gap_s,
            "max_gap_s": args.max_gap_s,
            "novelty_threshold": args.novelty_threshold,
            "blur_threshold": args.blur_threshold,
            "max_frames_per_video": args.max_frames_per_video,
        },
        "dataset_fingerprint_sha256": fingerprint,
        "dataset_fingerprint_schema": FINGERPRINT_SCHEMA,
        "videos": video_reports,
        "frames": all_frames,
        "warnings": [
            "unassigned frames must be assigned by capture_group before training",
            "test groups must be frozen before annotation-driven model iteration",
            "image prelabels are unreviewed model suggestions, never ground truth",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for frame in all_frames:
            stream.write(json.dumps(frame, ensure_ascii=False) + "\n")
    summary = {
        "output": str(output),
        "videos": len(video_reports),
        "frames": len(all_frames),
        "capture_groups": len(seen_groups),
        "splits": {name: sum(frame["split"] == name for frame in all_frames) for name in ("train", "val", "test", "unassigned")},
        "dataset_fingerprint_sha256": fingerprint,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
