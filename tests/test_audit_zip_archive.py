from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from tools.audit_zip_archive import audit_zip, sha256_file


def make_zip(path: Path) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("a.txt", "alpha")
        archive.writestr("nested/b.txt", "beta")


def test_audit_zip_validates_hash_size_and_crc(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    make_zip(archive)
    report = audit_zip(
        archive,
        expected_bytes=archive.stat().st_size,
        expected_sha256=sha256_file(archive),
    )
    assert report["passed"] is True
    assert report["file_member_count"] == 2
    assert report["uncompressed_file_bytes"] == 9


def test_audit_zip_rejects_wrong_size(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    make_zip(archive)
    with pytest.raises(ValueError, match="size mismatch"):
        audit_zip(archive, expected_bytes=archive.stat().st_size + 1)


def test_audit_zip_rejects_wrong_hash(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    make_zip(archive)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit_zip(archive, expected_sha256="0" * 64)


def test_audit_zip_rejects_invalid_archive(tmp_path: Path) -> None:
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="invalid ZIP"):
        audit_zip(archive)
