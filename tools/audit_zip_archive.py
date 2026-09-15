from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_zip(
    archive: Path,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> dict:
    archive = archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    size = archive.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"archive size mismatch: {size} != {expected_bytes}")
    digest = sha256_file(archive)
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise ValueError(f"archive SHA-256 mismatch: {digest} != {expected_sha256.lower()}")
    try:
        with ZipFile(archive) as handle:
            infos = handle.infolist()
            bad_member = handle.testzip()
    except BadZipFile as error:
        raise ValueError(f"invalid ZIP archive: {archive}") from error
    if bad_member is not None:
        raise ValueError(f"ZIP CRC failed for member: {bad_member}")
    files = [info for info in infos if not info.is_dir()]
    return {
        "schema": "zip-archive-integrity/1",
        "archive": str(archive),
        "bytes": size,
        "sha256": digest,
        "expected_bytes": expected_bytes,
        "expected_sha256": expected_sha256.lower() if expected_sha256 else None,
        "member_count": len(infos),
        "file_member_count": len(files),
        "uncompressed_file_bytes": sum(info.file_size for info in files),
        "compressed_file_bytes": sum(info.compress_size for info in files),
        "bad_member": None,
        "passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ZIP size, SHA-256, and every member CRC")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-bytes", type=int)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit_zip(
        args.archive,
        expected_bytes=args.expected_bytes,
        expected_sha256=args.expected_sha256,
    )
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
