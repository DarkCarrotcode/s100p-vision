from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import time

from remotezip import RemoteZip


DEFAULT_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=14egTCyC0Pampb7imrXVwaDRffHN7FZxh&export=download&confirm=t"
)
SPLITS = ("train", "val", "test")
ROOT = "multimodal_dataset"
IMAGE_DIRECTORY = f"{ROOT}/polL_color"
MASK_DIRECTORY = f"{ROOT}/GT"
LIST_DIRECTORY = f"{ROOT}/list_folder"
FRAME_PATTERN = re.compile(r"^(?P<scene>outscene\d+_\d+)_(?P<frame>\d+)$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_scene_medians(ids: list[str], count: int) -> list[str]:
    """Select one median frame from evenly spaced, distinct scene groups."""
    if count <= 0:
        raise ValueError("count must be positive")
    scenes: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for image_id in ids:
        match = FRAME_PATTERN.fullmatch(image_id)
        if match is None:
            raise ValueError(f"unsupported MCubeS image id: {image_id}")
        scenes[match.group("scene")].append((int(match.group("frame")), image_id))
    scene_names = sorted(scenes)
    if count > len(scene_names):
        raise ValueError(f"requested {count} scenes but split contains {len(scene_names)}")
    if count == 1:
        indexes = [len(scene_names) // 2]
    else:
        indexes = [round(index * (len(scene_names) - 1) / (count - 1)) for index in range(count)]
    if len(indexes) != len(set(indexes)):
        raise AssertionError("even scene selection produced duplicate indexes")
    selected = []
    for index in indexes:
        frames = sorted(scenes[scene_names[index]])
        selected.append(frames[(len(frames) - 1) // 2][1])
    return selected


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.part")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def read_member_with_retries(archive: RemoteZip, member: str, attempts: int = 5) -> tuple[bytes, int]:
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            return archive.read(member), attempt
        except Exception:  # RemoteZip may surface urllib3, zipfile, or I/O errors.
            if attempt == attempts:
                raise
            time.sleep(min(8.0, 0.5 * 2 ** (attempt - 1)))
    raise AssertionError("unreachable retry loop")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Range-extract a deterministic RGB+GT audit subset from the 9.96 GB MCubeS ZIP"
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--scenes-per-split", type=int, default=8)
    parser.add_argument("--maximum-total-mib", type=float, default=512.0)
    args = parser.parse_args()
    if args.scenes_per_split <= 0:
        raise SystemExit("--scenes-per-split must be positive")
    if args.maximum_total_mib <= 0:
        raise SystemExit("--maximum-total-mib must be positive")
    output = args.output.resolve()
    report_path = args.report.resolve()
    report = {
        "schema": "mcubes-selective-audit-extraction/1",
        "source": {
            "dataset": "MCubeS multimodal material segmentation dataset",
            "official_repository": "https://github.com/kyotovision-public/multimodal-material-segmentation",
            "url": args.url,
            "full_archive_downloaded": False,
            "access_method": "HTTP Range via RemoteZip",
        },
        "selection": {
            "method": "official split; evenly spaced sorted scene groups; median frame per scene",
            "scenes_per_split": args.scenes_per_split,
        },
        "complete": False,
        "records": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    started = time.perf_counter()
    try:
        with RemoteZip(args.url) as archive:
            info = {entry.filename: entry for entry in archive.infolist()}
            archive_bytes = archive.size()
            report["source"]["archive_member_count"] = len(info)
            if archive_bytes:
                report["source"]["archive_size_bytes"] = int(archive_bytes)

            selected_by_split: dict[str, list[str]] = {}
            list_records = {}
            requested: list[tuple[str, str, str]] = []
            for split in SPLITS:
                list_member = f"{LIST_DIRECTORY}/{split}.txt"
                list_bytes, _ = read_member_with_retries(archive, list_member)
                ids = [line.strip() for line in list_bytes.decode("utf-8").splitlines() if line.strip()]
                selected = select_scene_medians(ids, args.scenes_per_split)
                selected_by_split[split] = selected
                list_records[split] = {
                    "member": list_member,
                    "count": len(ids),
                    "sha256": sha256_bytes(list_bytes),
                }
                for image_id in selected:
                    requested.append((split, image_id, f"{IMAGE_DIRECTORY}/{image_id}.png"))
                    requested.append((split, image_id, f"{MASK_DIRECTORY}/{image_id}.png"))

            missing = [member for _, _, member in requested if member not in info]
            if missing:
                raise FileNotFoundError(f"selected members absent from archive: {missing[:3]}")
            total_uncompressed = sum(info[member].file_size for _, _, member in requested)
            maximum_bytes = int(args.maximum_total_mib * 1024 * 1024)
            if total_uncompressed > maximum_bytes:
                raise ValueError(
                    f"selection is {total_uncompressed} bytes, above maximum {maximum_bytes}; refusing extraction"
                )
            report["selection"].update({
                "official_split_lists": list_records,
                "selected_by_split": selected_by_split,
                "selected_frame_count": sum(map(len, selected_by_split.values())),
                "requested_member_count": len(requested),
                "total_uncompressed_bytes": total_uncompressed,
            })
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

            for split, image_id, member in requested:
                kind = "rgb" if member.startswith(f"{IMAGE_DIRECTORY}/") else "gt"
                destination = output / split / image_id / f"{kind}.png"
                entry = info[member]
                if destination.is_file():
                    data = destination.read_bytes()
                    source = "validated_existing"
                    attempts = 0
                else:
                    data, attempts = read_member_with_retries(archive, member)
                    atomic_write(destination, data)
                    source = "remote_range"
                if len(data) != entry.file_size:
                    raise ValueError(f"size mismatch for {member}")
                report["records"].append({
                    "split": split,
                    "image_id": image_id,
                    "kind": kind,
                    "member": member,
                    "output": str(destination),
                    "size_bytes": len(data),
                    "crc32": f"{entry.CRC:08x}",
                    "sha256": sha256_bytes(data),
                    "source": source,
                    "attempts": attempts,
                })
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["elapsed_seconds"] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise
    report["complete"] = True
    report["error"] = None
    report["elapsed_seconds"] = time.perf_counter() - started
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "complete": True,
        "selected_frames": report["selection"]["selected_frame_count"],
        "members": len(report["records"]),
        "bytes": report["selection"]["total_uncompressed_bytes"],
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
