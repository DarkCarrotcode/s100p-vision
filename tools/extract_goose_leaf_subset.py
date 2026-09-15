from __future__ import annotations

import argparse
import bz2
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import struct
import threading
import time
import zlib
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image


_LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
_LOCAL_HEADER_SIGNATURE = 0x04034B50
_THREAD_LOCAL = threading.local()


def decode_zip_member_blob(member, blob: bytes) -> bytes:
    """Decode one ranged ZIP member and enforce size/CRC integrity."""
    if len(blob) < _LOCAL_HEADER.size:
        raise ValueError("ranged ZIP member is shorter than its local header")
    (
        signature,
        _version_needed,
        flags,
        compression,
        _mtime,
        _mdate,
        _crc_local,
        _compressed_local,
        _size_local,
        name_length,
        extra_length,
    ) = _LOCAL_HEADER.unpack_from(blob)
    if signature != _LOCAL_HEADER_SIGNATURE:
        raise ValueError("ranged ZIP member has an invalid local-header signature")
    if flags & 0x1:
        raise ValueError("encrypted ZIP members are unsupported")
    start = _LOCAL_HEADER.size + name_length + extra_length
    end = start + int(member.compress_size)
    if len(blob) < end:
        raise ValueError("ranged ZIP member is truncated")
    compressed = blob[start:end]
    if compression == 0:
        payload = compressed
    elif compression == 8:
        payload = zlib.decompress(compressed, -15)
    elif compression == 12:
        payload = bz2.decompress(compressed)
    else:
        raise ValueError(f"unsupported ZIP compression method: {compression}")
    if len(payload) != int(member.file_size):
        raise ValueError("decoded ZIP member length differs from central directory")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != int(member.CRC):
        raise ValueError("decoded ZIP member CRC differs from central directory")
    return payload


def _thread_session():
    try:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util import Retry
    except ImportError as error:
        raise RuntimeError("requests is required for ranged ZIP extraction") from error
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        retries = Retry(
            total=6,
            connect=6,
            read=6,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
        )
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retries))
        _THREAD_LOCAL.session = session
    return session


def read_ranged_zip_member(
    url: str, member, *, verify: bool = True, attempts: int = 5
) -> bytes:
    """Read a member with one direct HTTP Range request where headers agree."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    # Central/local filename and extra lengths normally agree. Add 4 KiB slack
    # so a longer local extra block still fits in the same request.
    estimate = (
        _LOCAL_HEADER.size
        + len(member.filename.encode("utf-8"))
        + len(member.extra)
        + int(member.compress_size)
        + 4096
    )
    start = int(member.header_offset)
    end = start + estimate - 1
    last_error: Exception | None = None
    for attempt in range(attempts):
        response = None
        try:
            response = _thread_session().get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(30, 180),
                verify=verify,
            )
            response.raise_for_status()
            if response.status_code != 206 or "Content-Range" not in response.headers:
                raise ValueError("server did not honor the ZIP member Range request")
            return decode_zip_member_blob(member, response.content)
        except Exception as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
        finally:
            if response is not None:
                response.close()
    assert last_error is not None
    raise last_error


def read_with_retries(archive, member, attempts: int = 5) -> bytes:
    """Retry a single HTTP Range member after truncated remote responses."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return archive.read(member)
        except Exception as error:  # remotezip may surface urllib3, zipfile or I/O errors
            last_error = error
            if attempt + 1 == attempts:
                break
            time.sleep(min(4.0, 0.5 * (2**attempt)))
    assert last_error is not None
    raise last_error


def image_name_for_label(
    label_name: str, image_suffix: str = "_windshield_vis.png"
) -> str:
    path = PurePosixPath(label_name)
    if not path.name.endswith("_labelids.png"):
        raise ValueError(f"not a GOOSE label-id mask: {label_name}")
    if not image_suffix.startswith("_") or not image_suffix.lower().endswith(
        (".png", ".jpg", ".jpeg")
    ):
        raise ValueError(f"invalid image suffix: {image_suffix}")
    parts = list(path.parts)
    try:
        labels_index = parts.index("labels")
    except ValueError as error:
        raise ValueError(f"label path lacks labels component: {label_name}") from error
    parts[labels_index] = "images"
    parts[-1] = path.name.removesuffix("_labelids.png") + image_suffix
    return PurePosixPath(*parts).as_posix()


def matching_image_name_for_label(label_name: str, entries: dict[str, object]) -> str:
    """Resolve the unique visible image sharing a label frame's exact prefix."""
    label_path = PurePosixPath(label_name)
    if not label_path.name.endswith("_labelids.png"):
        raise ValueError(f"not a GOOSE label-id mask: {label_name}")
    parts = list(label_path.parts)
    try:
        parts[parts.index("labels")] = "images"
    except ValueError as error:
        raise ValueError(f"label path lacks labels component: {label_name}") from error
    image_parent = PurePosixPath(*parts[:-1])
    frame_prefix = label_path.name.removesuffix("_labelids.png") + "_"
    matches = sorted(
        name
        for name in entries
        if PurePosixPath(name).parent == image_parent
        and PurePosixPath(name).name.startswith(frame_prefix)
        and PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one matching visible image for {label_name}, got {matches}"
        )
    return matches[0]


def leaf_label_id(mapping: list[dict[str, str]]) -> int:
    matches = [row for row in mapping if row.get("class_name", "").strip().lower() == "leaves"]
    if len(matches) != 1:
        raise ValueError(f"expected one leaves mapping row, got {len(matches)}")
    return int(matches[0]["label_key"])


def interleave_by_sequence(entries: list) -> list:
    """Round-robin sequences while spreading early samples across each timeline."""
    grouped = defaultdict(list)
    for item in entries:
        grouped[PurePosixPath(item.filename).parent.name].append(item)
    for values in grouped.values():
        values.sort(key=lambda item: item.filename)

    def temporal_spread(values: list) -> list:
        if len(values) <= 2:
            return values
        indices: list[int] = []
        intervals = [(0, len(values))]
        while intervals:
            next_intervals = []
            for lower, upper in intervals:
                if lower >= upper:
                    continue
                middle = (lower + upper - 1) // 2
                indices.append(middle)
                next_intervals.extend(((lower, middle), (middle + 1, upper)))
            intervals = next_intervals
        if len(indices) != len(values) or len(set(indices)) != len(values):
            raise AssertionError("temporal spread did not preserve every archive member")
        return [values[index] for index in indices]

    grouped = {name: temporal_spread(values) for name, values in grouped.items()}
    ordered = []
    names = sorted(grouped)
    for index in range(max((len(grouped[name]) for name in names), default=0)):
        for name in names:
            if index < len(grouped[name]):
                ordered.append(grouped[name][index])
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Range-scan GOOSE masks for fallen-leaf patches (label ID 5; official policy uses a 400 px minimum, so this is not a complete single-leaf dataset)"
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence", action="append", required=True, help="Exact sequence directory; repeat")
    parser.add_argument("--max-samples", type=int, default=96)
    parser.add_argument(
        "--max-negative-samples",
        type=int,
        default=0,
        help="Also download this many masks below the leaf-pixel threshold as hard negatives",
    )
    parser.add_argument("--minimum-leaf-pixels", type=int, default=400)
    parser.add_argument("--scan-limit", type=int, default=0, help="0 scans all masks in selected sequences")
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Concurrent CRC-checked HTTP Range reads (default: 6)",
    )
    parser.add_argument(
        "--verify-range-reader",
        action="store_true",
        help="Compare one direct ranged member byte-for-byte with RemoteZip before extraction",
    )
    parser.add_argument("--insecure", action="store_true")
    args = parser.parse_args()
    if (
        args.max_samples < 0
        or args.max_negative_samples < 0
        or args.max_samples + args.max_negative_samples < 1
        or args.minimum_leaf_pixels < 1
        or args.scan_limit < 0
        or args.workers < 1
    ):
        raise SystemExit(
            "sample counts must be non-negative with a positive total; "
            "minimum-leaf-pixels must be positive and scan-limit non-negative"
        )

    try:
        from remotezip import RemoteZip
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util import Retry
    except ImportError as error:
        raise SystemExit("remotezip and requests are required: pip install remotezip") from error

    output = Path(args.output).resolve()
    image_output = output / "images"
    mask_output = output / "labels"
    image_output.mkdir(parents=True, exist_ok=True)
    mask_output.mkdir(parents=True, exist_ok=True)
    selected_sequences = set(args.sequence)
    selected: list[dict] = []
    positive_count = 0
    negative_count = 0
    scanned = 0
    downloaded_bytes = 0

    retries = Retry(
        total=6,
        connect=6,
        read=6,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retries))

    with RemoteZip(args.url, session=session, verify=not args.insecure) as archive:
        entries = {item.filename: item for item in archive.infolist() if not item.is_dir()}
        mapping_name = next(
            name for name in entries if PurePosixPath(name).name == "goose_label_mapping.csv"
        )
        mapping_bytes = read_ranged_zip_member(
            args.url, entries[mapping_name], verify=not args.insecure
        )
        mapping = list(csv.DictReader(io.StringIO(mapping_bytes.decode("utf-8-sig"))))
        leaves_id = leaf_label_id(mapping)
        labels = interleave_by_sequence(
            [
                item for item in entries.values()
                if item.filename.endswith("_labelids.png")
                and PurePosixPath(item.filename).parent.name in selected_sequences
            ]
        )
        range_reader_verified = False
        if args.verify_range_reader:
            if not labels:
                raise RuntimeError("no selected label member is available for reader verification")
            reference = read_with_retries(archive, labels[0])
            ranged = read_ranged_zip_member(
                args.url, labels[0], verify=not args.insecure
            )
            if reference != ranged:
                raise RuntimeError("direct Range reader differs from RemoteZip reference bytes")
            range_reader_verified = True
        if args.scan_limit:
            labels = labels[: args.scan_limit]

        def paths_for(label_entry):
            image_name = matching_image_name_for_label(label_entry.filename, entries)
            sequence = PurePosixPath(label_entry.filename).parent.name
            stem = PurePosixPath(image_name).name.removesuffix("_windshield_vis.png")
            image_path = image_output / sequence / f"{stem}.png"
            mask_path = mask_output / sequence / f"{stem}.png"
            return image_name, sequence, stem, image_path, mask_path

        batch_size = args.workers * 4
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for batch_start in range(0, len(labels), batch_size):
                if (
                    positive_count >= args.max_samples
                    and negative_count >= args.max_negative_samples
                ):
                    break
                batch = labels[batch_start : batch_start + batch_size]
                mask_jobs = []
                for label_entry in batch:
                    *_, mask_path = paths_for(label_entry)
                    mask_jobs.append(
                        mask_path.read_bytes()
                        if mask_path.is_file()
                        else executor.submit(
                            read_ranged_zip_member,
                            args.url,
                            label_entry,
                            verify=not args.insecure,
                        )
                    )
                mask_payloads = [
                    job if isinstance(job, bytes) else job.result()
                    for job in mask_jobs
                ]
                candidates = []
                for label_entry, mask_bytes in zip(batch, mask_payloads):
                    if (
                        positive_count >= args.max_samples
                        and negative_count >= args.max_negative_samples
                    ):
                        break
                    scanned += 1
                    image_name, sequence, stem, image_path, mask_path = paths_for(
                        label_entry
                    )
                    with Image.open(io.BytesIO(mask_bytes)) as mask_image:
                        mask = np.asarray(mask_image)
                    count = int(np.count_nonzero(mask == leaves_id))
                    kind = (
                        "positive"
                        if count >= args.minimum_leaf_pixels
                        else "negative"
                    )
                    wanted = (
                        kind == "positive" and positive_count < args.max_samples
                    ) or (
                        kind == "negative"
                        and negative_count < args.max_negative_samples
                    )
                    if not wanted:
                        if scanned % 25 == 0:
                            print(json.dumps({
                                "masks_scanned": scanned,
                                "positive": positive_count,
                                "negative": negative_count,
                            }), flush=True)
                        continue
                    positive_count += int(kind == "positive")
                    negative_count += int(kind == "negative")
                    candidates.append(
                        {
                            "label_entry": label_entry,
                            "mask_bytes": mask_bytes,
                            "image_name": image_name,
                            "sequence": sequence,
                            "stem": stem,
                            "image_path": image_path,
                            "mask_path": mask_path,
                            "kind": kind,
                            "leaf_pixels": count,
                            "scan_count": scanned,
                            "positive_count": positive_count,
                            "negative_count": negative_count,
                        }
                    )

                image_jobs = {}
                for index, candidate in enumerate(candidates):
                    if candidate["image_path"].is_file() and candidate[
                        "mask_path"
                    ].is_file():
                        continue
                    image_entry = entries.get(candidate["image_name"])
                    if image_entry is None:
                        raise RuntimeError(
                            "matching image is missing for "
                            f"{candidate['label_entry'].filename}: {candidate['image_name']}"
                        )
                    image_jobs[index] = executor.submit(
                        read_ranged_zip_member,
                        args.url,
                        image_entry,
                        verify=not args.insecure,
                    )

                for index, candidate in enumerate(candidates):
                    image_path = candidate["image_path"]
                    mask_path = candidate["mask_path"]
                    if index not in image_jobs:
                        selected.append({
                            "sequence": candidate["sequence"],
                            "stem": candidate["stem"],
                            "kind": candidate["kind"],
                            "leaf_pixels": candidate["leaf_pixels"],
                            "image_archive_path": candidate["image_name"],
                            "mask_archive_path": candidate["label_entry"].filename,
                            "image_bytes": image_path.stat().st_size,
                            "mask_bytes": mask_path.stat().st_size,
                            "resumed": True,
                        })
                        print(json.dumps({
                            "masks_scanned": candidate["scan_count"],
                            "positive": candidate["positive_count"],
                            "negative": candidate["negative_count"],
                            "resumed": True,
                        }), flush=True)
                        continue
                    image_bytes = image_jobs[index].result()
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        image.verify()
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    image_path.write_bytes(image_bytes)
                    mask_path.write_bytes(candidate["mask_bytes"])
                    downloaded_bytes += len(image_bytes) + len(candidate["mask_bytes"])
                    selected.append({
                        "sequence": candidate["sequence"],
                        "stem": candidate["stem"],
                        "kind": candidate["kind"],
                        "leaf_pixels": candidate["leaf_pixels"],
                        "image_archive_path": candidate["image_name"],
                        "mask_archive_path": candidate["label_entry"].filename,
                        "image_bytes": len(image_bytes),
                        "mask_bytes": len(candidate["mask_bytes"]),
                    })
                    print(json.dumps({
                        "masks_scanned": candidate["scan_count"],
                        "positive": candidate["positive_count"],
                        "negative": candidate["negative_count"],
                        "latest_leaf_pixels": candidate["leaf_pixels"],
                    }), flush=True)

        (output / "goose_label_mapping.csv").write_bytes(mapping_bytes)
        license_name = next(
            (name for name in entries if PurePosixPath(name).name.upper() == "LICENSE"), None
        )
        if license_name is not None:
            (output / "LICENSE").write_bytes(
                read_ranged_zip_member(
                    args.url, entries[license_name], verify=not args.insecure
                )
            )

    report = {
        "source_url": args.url,
        "license": "CC BY-SA 4.0 (copied from the official archive when present)",
        "leaf_label_id": leaves_id,
        "requested_sequences": sorted(selected_sequences),
        "sequence_member_order": "temporal_midpoint_breadth_first_then_sequence_round_robin",
        "http_range_workers": args.workers,
        "range_reader_verified_against_remotezip": range_reader_verified,
        "minimum_leaf_pixels": args.minimum_leaf_pixels,
        "masks_scanned": scanned,
        "selected_count": len(selected),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "subset_bytes": sum(item["image_bytes"] + item["mask_bytes"] for item in selected),
        "new_downloaded_bytes_this_run": downloaded_bytes,
        "records": selected,
        "warning": (
            "This is public off-road robot data, not a target-sweeper acceptance set. "
            "Keep sequences grouped when creating train/validation splits."
        ),
    }
    (output / "subset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
