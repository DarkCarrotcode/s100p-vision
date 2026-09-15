from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zlib


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_jpeg(payload: bytes, suffix: str) -> tuple[bytes, bool]:
    if suffix.lower() not in {".jpg", ".jpeg"} or payload.endswith(b"\xff\xd9"):
        return payload, False
    return payload + b"\xff\xd9", True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Restore source bytes and append a missing JPEG EOI without recompressing pixels"
    )
    parser.add_argument("--dataset-root", required=True, type=Path)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    report_path = root / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "plitterstreet-candidate-detection-subset/2":
        raise SystemExit("canonicalization is restricted to candidate detection subset schema /2")
    source = report.get("source_images_archive")
    url = source.get("url") if isinstance(source, dict) else None
    if not url:
        raise SystemExit("report must bind a remote source_images_archive.url")

    try:
        from remotezip import RemoteZip
    except ImportError as error:
        raise SystemExit("remotezip is required to restore changed source bytes") from error

    restored = []
    eoi_appended = []
    archive = None
    try:
        for record in report["records"]:
            path = root / "images" / str(record["split"]) / str(record["file_name"])
            current = path.read_bytes()
            source_sha = str(record.get("source_payload_sha256", record["payload_sha256"]))
            if sha256_bytes(current) == source_sha:
                official = current
            else:
                if archive is None:
                    archive = RemoteZip(url)
                member = f"images/{record['file_name']}"
                official = archive.read(member)
                if sha256_bytes(official) != source_sha:
                    raise ValueError(f"official source hash mismatch: {member}")
                if (zlib.crc32(official) & 0xFFFFFFFF) != int(record["remote_crc32"], 16):
                    raise ValueError(f"official source CRC mismatch: {member}")
                restored.append(str(record["file_name"]))
            canonical, appended = canonical_jpeg(official, path.suffix)
            if current != canonical:
                path.write_bytes(canonical)
            record["source_payload_sha256"] = source_sha
            record["payload_sha256"] = sha256_bytes(canonical)
            record["jpeg_eoi_appended"] = appended
            if appended:
                eoi_appended.append(str(record["file_name"]))
    finally:
        if archive is not None:
            archive.close()

    report["all_payload_hashes_unique"] = (
        len({record["payload_sha256"] for record in report["records"]})
        == len(report["records"])
    )
    report["image_canonicalization"] = {
        "policy": (
            "Restore exact official archive bytes by source SHA-256 and CRC when changed; "
            "for JPEG only, append missing FFD9 EOI bytes without decoding or recompressing pixels."
        ),
        "restored_source_files": restored,
        "jpeg_eoi_appended_files": eoi_appended,
        "canonical_payload_sha256_field": "payload_sha256",
        "official_archive_sha256_field": "source_payload_sha256",
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["image_canonicalization"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
