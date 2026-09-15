from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

from tools.prepare_vehicle_video import FINGERPRINT_SCHEMA, IMAGE_SCHEMA, dataset_fingerprint, sha256_file


def _nonempty(value: Any, name: str, source: str) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{source} has no {name}")
    return result


def _merge_capture_manifests_into(
    manifest_paths: list[Path],
    output: Path,
    *,
    storage_preflight: dict[str, int],
) -> dict[str, Any]:
    if len(manifest_paths) < 2:
        raise ValueError("at least two capture manifests are required for a merged release")
    destination_manifest = output / "dataset_manifest.json"
    if destination_manifest.exists():
        raise FileExistsError(f"refusing to overwrite merged capture manifest: {destination_manifest}")

    merged_frames: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    image_ids: set[str] = set()
    image_hash_sources: dict[str, str] = {}
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_provenance: dict[str, tuple[str, str, str, str]] = {}
    video_hash_groups: dict[str, str] = {}

    for manifest_path in manifest_paths:
        manifest_path = manifest_path.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != IMAGE_SCHEMA:
            raise ValueError(f"unsupported capture manifest schema in {manifest_path}")
        if manifest.get("dataset_fingerprint_schema") != FINGERPRINT_SCHEMA:
            raise ValueError(f"capture manifest lacks provenance-bound fingerprint schema: {manifest_path}")
        if manifest.get("dataset_fingerprint_sha256") != dataset_fingerprint(manifest.get("frames", [])):
            raise ValueError(f"capture manifest fingerprint does not match its frames: {manifest_path}")
        source_root = manifest_path.parent.resolve()
        capture = manifest.get("capture", {})
        frame_count_before = len(merged_frames)
        source_groups: set[str] = set()
        for frame in manifest.get("frames", []):
            image_id = _nonempty(frame.get("image_id"), "image_id", str(manifest_path))
            if image_id in image_ids:
                raise ValueError(f"duplicate image_id across capture manifests: {image_id}")
            image_ids.add(image_id)
            group = _nonempty(frame.get("capture_group"), "capture_group", image_id)
            session = _nonempty(
                frame.get("capture_session", capture.get("session")), "capture_session", image_id
            )
            route = _nonempty(frame.get("capture_route", capture.get("route")), "capture_route", image_id)
            camera_id = _nonempty(frame.get("camera_id", capture.get("camera_id")), "camera_id", image_id)
            video_hash = _nonempty(frame.get("source_video_sha256"), "source_video_sha256", image_id)
            if len(video_hash) != 64 or any(character not in "0123456789abcdefABCDEF" for character in video_hash):
                raise ValueError(f"frame {image_id} has invalid source_video_sha256")
            split = str(frame.get("split", "unassigned"))
            if split not in {"train", "val", "test", "unassigned"}:
                raise ValueError(f"frame {image_id} has invalid split: {split}")
            provenance = (session, route, camera_id, video_hash)
            if group in group_provenance and group_provenance[group] != provenance:
                raise ValueError(f"capture_group {group} has conflicting provenance")
            group_provenance[group] = provenance
            if video_hash in video_hash_groups and video_hash_groups[video_hash] != group:
                raise ValueError(
                    f"the same source video appears in multiple capture groups: "
                    f"{video_hash_groups[video_hash]}, {group}"
                )
            video_hash_groups[video_hash] = group
            group_splits[group].add(split)
            source_image = (source_root / str(frame["image"])).resolve()
            try:
                source_image.relative_to(source_root)
            except ValueError as error:
                raise ValueError(f"frame {image_id} image path escapes its source capture root") from error
            if not source_image.is_file():
                raise ValueError(f"frame {image_id} image is missing: {source_image}")
            image_hash = sha256_file(source_image)
            if image_hash != frame.get("sha256"):
                raise ValueError(f"frame {image_id} image SHA-256 differs from its source manifest")
            if image_hash in image_hash_sources:
                raise ValueError(
                    f"duplicate image content would inflate independent support: "
                    f"{image_hash_sources[image_hash]}, {image_id}"
                )
            image_hash_sources[image_hash] = image_id
            suffix = source_image.suffix.lower() or ".img"
            destination = output / "frames" / group / f"{image_id}{suffix}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, destination)
            copied_hash = sha256_file(destination)
            if copied_hash != image_hash:
                raise RuntimeError(f"copied frame hash mismatch: {destination}")
            merged_frames.append(
                {
                    **frame,
                    "image_id": image_id,
                    "image": destination.relative_to(output).as_posix(),
                    "capture_group": group,
                    "capture_session": session,
                    "capture_route": route,
                    "camera_id": camera_id,
                    "source_video_sha256": video_hash,
                    "split": split,
                    "conditions": sorted(set(str(value) for value in frame.get("conditions", []))),
                    "sha256": copied_hash,
                    "source_manifest_sha256": sha256_file(manifest_path),
                }
            )
            source_groups.add(group)
        source_records.append(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "dataset_fingerprint_sha256": manifest.get("dataset_fingerprint_sha256"),
                "frames": len(merged_frames) - frame_count_before,
                "capture_groups": sorted(source_groups),
            }
        )

    non_atomic = {group: sorted(splits) for group, splits in group_splits.items() if len(splits) != 1}
    if non_atomic:
        raise ValueError(f"capture groups cross splits: {non_atomic}")
    merged_frames.sort(key=lambda row: (row["capture_group"], float(row.get("timestamp_s", 0.0)), row["image_id"]))
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = dataset_fingerprint(merged_frames)
    sessions = sorted({row["capture_session"] for row in merged_frames})
    routes = sorted({row["capture_route"] for row in merged_frames})
    camera_ids = sorted({row["camera_id"] for row in merged_frames})
    conditions = sorted({value for row in merged_frames for value in row.get("conditions", [])})
    payload = {
        "schema": IMAGE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_kind": "merged_independent_captures",
        "capture": {
            "sessions": sessions,
            "routes": routes,
            "camera_ids": camera_ids,
            "conditions": conditions,
        },
        "split_policy": {
            "name": "preserved_from_source_manifests",
            "invariant": "each source-video capture_group belongs to exactly one split",
        },
        "dataset_fingerprint_sha256": fingerprint,
        "dataset_fingerprint_schema": FINGERPRINT_SCHEMA,
        "source_manifests": source_records,
        "storage_preflight": storage_preflight,
        "videos": [
            {
                "capture_group": group,
                "capture_session": provenance[0],
                "capture_route": provenance[1],
                "camera_id": provenance[2],
                "source_sha256": provenance[3],
                "split": next(iter(group_splits[group])),
                "selected_count": sum(row["capture_group"] == group for row in merged_frames),
            }
            for group, provenance in sorted(group_provenance.items())
        ],
        "frames": merged_frames,
        "warnings": [
            "Assign all unassigned groups before preannotation or training.",
            "Test groups must remain excluded from preannotation, training, active learning and threshold selection.",
            "Frame count is not independent sample count; acceptance also checks capture groups, sessions and routes.",
        ],
    }
    destination_manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for frame in merged_frames:
            stream.write(json.dumps(frame, ensure_ascii=False) + "\n")
    return payload


def merge_capture_manifests(
    manifest_paths: list[Path],
    output: Path,
    *,
    minimum_free_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite merged capture directory: {output}")
    if len(manifest_paths) < 2:
        raise ValueError("at least two capture manifests are required for a merged release")
    if (
        not isinstance(minimum_free_bytes, int)
        or isinstance(minimum_free_bytes, bool)
        or minimum_free_bytes < 0
    ):
        raise ValueError("minimum_free_bytes must be a nonnegative integer")
    output.parent.mkdir(parents=True, exist_ok=True)
    copy_bytes = 0
    for manifest_path in manifest_paths:
        resolved_manifest = manifest_path.resolve()
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        source_root = resolved_manifest.parent.resolve()
        frames = manifest.get("frames")
        if not isinstance(frames, list):
            raise ValueError(f"capture manifest frames are invalid: {resolved_manifest}")
        for frame in frames:
            source_image = (source_root / str(frame["image"])).resolve()
            try:
                source_image.relative_to(source_root)
            except ValueError as error:
                raise ValueError(
                    f"frame image path escapes its source capture root: {source_image}"
                ) from error
            if not source_image.is_file():
                raise ValueError(f"frame image is missing: {source_image}")
            copy_bytes += source_image.stat().st_size
    free_before = shutil.disk_usage(output.parent).free
    required = copy_bytes + minimum_free_bytes
    if free_before < required:
        raise ValueError(
            "insufficient free space for merged capture copy: "
            f"free={free_before}, copy={copy_bytes}, reserve={minimum_free_bytes}"
        )
    storage_preflight = {
        "source_frame_bytes": copy_bytes,
        "minimum_free_reserve_bytes": minimum_free_bytes,
        "free_before_bytes": free_before,
        "estimated_free_after_bytes": free_before - copy_bytes,
    }
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.merge-", dir=output.parent))
    try:
        payload = _merge_capture_manifests_into(
            manifest_paths,
            staging,
            storage_preflight=storage_preflight,
        )
        staging.replace(output)
        return payload
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge independent target-vehicle capture manifests with copied hash-verified frames")
    parser.add_argument("--manifest", action="append", required=True, help="Repeat for each date/route capture manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--minimum-free-gib",
        type=float,
        default=2.0,
        help="Fail before copying unless this much free space remains (default: 2 GiB)",
    )
    args = parser.parse_args()
    if (
        isinstance(args.minimum_free_gib, bool)
        or not math.isfinite(args.minimum_free_gib)
        or args.minimum_free_gib < 0.0
    ):
        raise SystemExit("--minimum-free-gib must be finite and nonnegative")
    try:
        payload = merge_capture_manifests(
            [Path(value) for value in args.manifest],
            Path(args.output).resolve(),
            minimum_free_bytes=int(args.minimum_free_gib * 1024**3),
        )
    except (FileExistsError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(
        json.dumps(
            {
                "output": str(Path(args.output).resolve()),
                "source_manifests": len(payload["source_manifests"]),
                "frames": len(payload["frames"]),
                "capture_groups": len(payload["videos"]),
                "sessions": len(payload["capture"]["sessions"]),
                "routes": len(payload["capture"]["routes"]),
                "dataset_fingerprint_sha256": payload["dataset_fingerprint_sha256"],
                "storage_preflight": payload["storage_preflight"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
