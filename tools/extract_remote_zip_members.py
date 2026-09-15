from __future__ import annotations

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import struct
import time
import zlib

import requests


CENTRAL_SIGNATURE = b"PK\x01\x02"
LOCAL_SIGNATURE = b"PK\x03\x04"
ZIP64_EXTRA_ID = 0x0001


@dataclass(frozen=True)
class ZipMember:
    name: str
    flags: int
    compression: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int


def _zip64_values(
    extra: bytes,
    uncompressed_size: int,
    compressed_size: int,
    local_header_offset: int,
) -> tuple[int, int, int]:
    position = 0
    payload = None
    while position + 4 <= len(extra):
        field_id, size = struct.unpack_from("<HH", extra, position)
        position += 4
        field = extra[position : position + size]
        position += size
        if field_id == ZIP64_EXTRA_ID:
            payload = field
            break
    values = []
    cursor = 0
    for original in (uncompressed_size, compressed_size, local_header_offset):
        if original == 0xFFFFFFFF:
            if payload is None or cursor + 8 > len(payload):
                raise ValueError("ZIP64 entry is missing a required 64-bit size or offset")
            values.append(struct.unpack_from("<Q", payload, cursor)[0])
            cursor += 8
        else:
            values.append(original)
    return values[0], values[1], values[2]


def parse_central_directory(data: bytes) -> dict[str, ZipMember]:
    members: dict[str, ZipMember] = {}
    position = 0
    while position + 46 <= len(data) and data[position : position + 4] == CENTRAL_SIGNATURE:
        fields = struct.unpack_from("<4s6H3L5H2L", data, position)
        (
            _signature,
            _made_by,
            _needed,
            flags,
            compression,
            _mtime,
            _mdate,
            crc32,
            compressed_size,
            uncompressed_size,
            filename_length,
            extra_length,
            comment_length,
            _disk,
            _internal_attributes,
            _external_attributes,
            local_header_offset,
        ) = fields
        start = position + 46
        end = start + filename_length + extra_length + comment_length
        if end > len(data):
            raise ValueError("truncated ZIP central directory entry")
        filename_bytes = data[start : start + filename_length]
        encoding = "utf-8" if flags & 0x800 else "cp437"
        name = filename_bytes.decode(encoding)
        extra = data[start + filename_length : start + filename_length + extra_length]
        uncompressed_size, compressed_size, local_header_offset = _zip64_values(
            extra, uncompressed_size, compressed_size, local_header_offset
        )
        if name in members:
            raise ValueError(f"duplicate ZIP member name: {name}")
        members[name] = ZipMember(
            name=name,
            flags=flags,
            compression=compression,
            crc32=crc32,
            compressed_size=compressed_size,
            uncompressed_size=uncompressed_size,
            local_header_offset=local_header_offset,
        )
        position = end
    if not members:
        raise ValueError("no ZIP central directory entries found")
    return members


def decode_local_record(member: ZipMember, record: bytes) -> bytes:
    if len(record) < 30 or record[:4] != LOCAL_SIGNATURE:
        raise ValueError(f"invalid local header for {member.name}")
    fields = struct.unpack_from("<4s5H3L2H", record, 0)
    flags = fields[2]
    compression = fields[3]
    filename_length = fields[-2]
    extra_length = fields[-1]
    if flags & 0x1:
        raise ValueError(f"encrypted ZIP member is unsupported: {member.name}")
    if compression != member.compression:
        raise ValueError(f"local/central compression mismatch: {member.name}")
    payload_start = 30 + filename_length + extra_length
    payload_end = payload_start + member.compressed_size
    if payload_end > len(record):
        raise ValueError(f"truncated compressed payload for {member.name}")
    compressed = record[payload_start:payload_end]
    if compression == 0:
        decoded = compressed
    elif compression == 8:
        decoded = zlib.decompress(compressed, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"unsupported ZIP compression method {compression}: {member.name}")
    if len(decoded) != member.uncompressed_size:
        raise ValueError(f"uncompressed size mismatch for {member.name}")
    if zlib.crc32(decoded) & 0xFFFFFFFF != member.crc32:
        raise ValueError(f"CRC-32 mismatch for {member.name}")
    return decoded


def fetch_member(
    session: requests.Session,
    url: str,
    member: ZipMember,
    *,
    header_allowance: int = 65_536,
    maximum_attempts: int = 5,
) -> tuple[bytes, dict]:
    end = member.local_header_offset + member.compressed_size + header_allowance - 1
    for attempt in range(1, maximum_attempts + 1):
        try:
            response = session.get(
                url,
                headers={"Range": f"bytes={member.local_header_offset}-{end}"},
                allow_redirects=True,
                stream=True,
                timeout=(30, 240),
            )
            with response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(
                        f"server ignored Range for {member.name}; "
                        "refusing a possible full-archive download before reading its body"
                    )
                content_range = response.headers.get("Content-Range", "")
                expected_prefix = f"bytes {member.local_header_offset}-"
                if not content_range.startswith(expected_prefix):
                    raise ValueError(
                        f"unexpected Content-Range for {member.name}: {content_range!r}"
                    )
                return decode_local_record(member, response.content), {
                    "source": "remote_range",
                    "content_range": content_range,
                    "etag": response.headers.get("ETag"),
                    "attempts": attempt,
                }
        except requests.RequestException:
            if attempt >= maximum_attempts:
                raise
            time.sleep(min(8.0, 0.5 * (2 ** (attempt - 1))))
    raise AssertionError("unreachable retry loop")


def validate_existing(member: ZipMember, path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) != member.uncompressed_size:
        raise ValueError(
            f"existing member size mismatch for {member.name}: "
            f"{len(data)} != {member.uncompressed_size}"
        )
    if zlib.crc32(data) & 0xFFFFFFFF != member.crc32:
        raise ValueError(f"existing member CRC-32 mismatch for {member.name}")
    return data


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.part")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def safe_output_path(root: Path, member_name: str) -> Path:
    leaf = PurePosixPath(member_name).name
    if not leaf or leaf in {".", ".."}:
        raise ValueError(f"unsafe member name: {member_name!r}")
    return root / leaf


def _fetch_with_private_session(
    url: str,
    member: ZipMember,
    maximum_attempts: int,
) -> tuple[bytes, dict]:
    with requests.Session() as session:
        return fetch_member(
            session,
            url,
            member,
            maximum_attempts=maximum_attempts,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract selected members from a large remote ZIP using HTTP byte ranges"
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--directory-file", required=True, type=Path)
    parser.add_argument("--member", action="append", default=[])
    parser.add_argument(
        "--member-file",
        action="append",
        type=Path,
        default=[],
        help="UTF-8 file containing one remote ZIP member per line",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--maximum-member-mib", type=float, default=50.0)
    parser.add_argument("--maximum-attempts", type=int, default=5)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Bounded concurrent Range requests; each worker uses a private HTTP session",
    )
    args = parser.parse_args()
    if args.maximum_member_mib <= 0:
        raise SystemExit("--maximum-member-mib must be positive")
    if args.maximum_attempts <= 0:
        raise SystemExit("--maximum-attempts must be positive")
    if args.workers <= 0 or args.workers > 8:
        raise SystemExit("--workers must be between 1 and 8")
    requested = list(args.member)
    for path in args.member_file:
        requested.extend(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not requested:
        raise SystemExit("at least one --member or --member-file entry is required")
    if len(requested) != len(set(requested)):
        raise SystemExit("duplicate requested remote ZIP member")
    members = parse_central_directory(args.directory_file.read_bytes())
    selected = []
    maximum_bytes = int(args.maximum_member_mib * 1024 * 1024)
    for name in requested:
        if name not in members:
            raise SystemExit(f"member not found in central directory: {name}")
        member = members[name]
        if member.uncompressed_size > maximum_bytes:
            raise SystemExit(
                f"member exceeds --maximum-member-mib: {name} ({member.uncompressed_size} bytes)"
            )
        selected.append(member)
    output_paths = [safe_output_path(args.output, member.name) for member in selected]
    if len(output_paths) != len(set(output_paths)):
        raise SystemExit("requested ZIP members collide after safe output path flattening")

    report = {
        "schema": "remote-zip-selective-extraction/1",
        "url": args.url,
        "central_directory_sha256": hashlib.sha256(
            args.directory_file.read_bytes()
        ).hexdigest(),
        "central_directory_entries": len(members),
        "requested_members": len(selected),
        "workers": args.workers,
        "complete": False,
        "completed_members": 0,
        "records": [],
    }
    requested_order = {member.name: index for index, member in enumerate(selected)}
    args.output.mkdir(parents=True, exist_ok=True)
    _write_report(args.report, report)
    try:
        existing: list[tuple[ZipMember, bytes, dict]] = []
        missing: list[ZipMember] = []
        for member, destination in zip(selected, output_paths):
            if destination.exists():
                existing.append((
                    member,
                    validate_existing(member, destination),
                    {"source": "validated_existing", "attempts": 0},
                ))
            else:
                missing.append(member)

        def commit(member: ZipMember, decoded: bytes, http: dict) -> None:
            destination = safe_output_path(args.output, member.name)
            if http["source"] == "remote_range":
                temporary = destination.with_name(f"{destination.name}.part")
                temporary.write_bytes(decoded)
                os.replace(temporary, destination)
            report["records"].append({
                "member": member.name,
                "output": str(destination.resolve()),
                "size_bytes": len(decoded),
                "sha256": hashlib.sha256(decoded).hexdigest(),
                "crc32": f"{member.crc32:08x}",
                "compression": member.compression,
                "http": http,
            })
            report["records"].sort(
                key=lambda record: requested_order[record["member"]]
            )
            report["completed_members"] = len(report["records"])
            _write_report(args.report, report)

        for member, decoded, http in existing:
            commit(member, decoded, http)

        if args.workers == 1:
            with requests.Session() as session:
                for member in missing:
                    decoded, http = fetch_member(
                        session,
                        args.url,
                        member,
                        maximum_attempts=args.maximum_attempts,
                    )
                    commit(member, decoded, http)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(
                        _fetch_with_private_session,
                        args.url,
                        member,
                        args.maximum_attempts,
                    ): member
                    for member in missing
                }
                for future in as_completed(futures):
                    member = futures[future]
                    decoded, http = future.result()
                    commit(member, decoded, http)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        _write_report(args.report, report)
        raise
    report["complete"] = True
    report["error"] = None
    _write_report(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
