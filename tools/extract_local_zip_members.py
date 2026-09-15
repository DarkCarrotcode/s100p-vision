from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zlib
from zipfile import ZipFile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_flat_path(root: Path, member: str) -> Path:
    if member.endswith("/"):
        raise ValueError(f"unsafe ZIP member: {member!r}")
    leaf = PurePosixPath(member).name
    if not leaf or leaf in {".", ".."}:
        raise ValueError(f"unsafe ZIP member: {member!r}")
    return root / leaf


def valid_existing(path: Path, size: int, crc: int) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xFFFFFFFF == crc


def extract(archive: Path, members: list[str], output: Path, report_path: Path) -> dict:
    if not members or len(members) != len(set(members)):
        raise ValueError("member list must be non-empty and unique")
    output = output.resolve()
    destinations = [safe_flat_path(output, member) for member in members]
    if len(destinations) != len(set(destinations)):
        raise ValueError("ZIP members collide after flattening")
    report = {
        "schema": "local-zip-selective-extraction/1",
        "archive": str(archive.resolve()),
        "archive_sha256": sha256(archive.resolve()),
        "requested_members": len(members),
        "complete": False,
        "records": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive.resolve()) as zip_file:
        infos = {info.filename: info for info in zip_file.infolist()}
        for member, destination in zip(members, destinations):
            if member not in infos:
                raise ValueError(f"member not found: {member}")
            info = infos[member]
            reused = valid_existing(destination, info.file_size, info.CRC)
            if not reused:
                temporary = destination.with_name(destination.name + ".part")
                checksum = 0
                size = 0
                with zip_file.open(info) as source, temporary.open("wb") as target:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(chunk)
                        size += len(chunk)
                        checksum = zlib.crc32(chunk, checksum)
                if size != info.file_size or checksum & 0xFFFFFFFF != info.CRC:
                    temporary.unlink(missing_ok=True)
                    raise ValueError(f"size/CRC mismatch after extraction: {member}")
                os.replace(temporary, destination)
            report["records"].append({
                "member": member,
                "path": str(destination),
                "bytes": info.file_size,
                "crc32": f"{info.CRC:08x}",
                "sha256": sha256(destination),
                "source": "validated_existing" if reused else "local_zip",
            })
    report["complete"] = True
    report["completed_members"] = len(report["records"])
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = report_path.with_name(report_path.name + ".part")
    temporary_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_report, report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="CRC-validated selective extraction from a local ZIP")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--member-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    members = [
        line.strip() for line in args.member_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    result = extract(args.archive, members, args.output, args.report)
    print(json.dumps({
        "archive_sha256": result["archive_sha256"],
        "completed_members": result["completed_members"],
        "complete": result["complete"],
    }, indent=2))


if __name__ == "__main__":
    main()
