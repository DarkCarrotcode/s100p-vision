from __future__ import annotations

from pathlib import Path
import struct
import zipfile

from tools.extract_remote_zip_members import (
    decode_local_record,
    parse_central_directory,
    validate_existing,
)


def test_parse_and_decode_local_record(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    payload = b"selective range extraction\n" * 20
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("images/example.jpg", payload)
    archive_bytes = archive_path.read_bytes()
    eocd = archive_bytes.rfind(b"PK\x05\x06")
    central_size, central_offset = struct.unpack_from("<LL", archive_bytes, eocd + 12)
    members = parse_central_directory(
        archive_bytes[central_offset : central_offset + central_size]
    )
    member = members["images/example.jpg"]
    local_record = archive_bytes[member.local_header_offset : central_offset]
    assert decode_local_record(member, local_record) == payload
    extracted = tmp_path / "example.jpg"
    extracted.write_bytes(payload)
    assert validate_existing(member, extracted) == payload


def test_existing_member_validation_rejects_corruption(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("images/example.jpg", b"correct")
    archive_bytes = archive_path.read_bytes()
    eocd = archive_bytes.rfind(b"PK\x05\x06")
    central_size, central_offset = struct.unpack_from("<LL", archive_bytes, eocd + 12)
    member = parse_central_directory(
        archive_bytes[central_offset : central_offset + central_size]
    )["images/example.jpg"]
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"wrong!!")
    try:
        validate_existing(member, corrupt)
    except ValueError as error:
        assert "CRC-32" in str(error)
    else:
        raise AssertionError("corrupt resumed member must fail closed")
