from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.extract_local_zip_members import extract, safe_flat_path


def test_extract_validates_and_resumes(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("root/train/a.bin", b"alpha")
        handle.writestr("root/test/b.bin", b"beta")
    output = tmp_path / "output"
    report = tmp_path / "report.json"
    first = extract(archive, ["root/train/a.bin", "root/test/b.bin"], output, report)
    assert [row["source"] for row in first["records"]] == ["local_zip", "local_zip"]
    second = extract(archive, ["root/train/a.bin", "root/test/b.bin"], output, report)
    assert [row["source"] for row in second["records"]] == [
        "validated_existing", "validated_existing"
    ]


def test_rejects_flattened_collision(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("a/item.bin", b"a")
        handle.writestr("b/item.bin", b"b")
    with pytest.raises(ValueError, match="collide"):
        extract(archive, ["a/item.bin", "b/item.bin"], tmp_path / "out", tmp_path / "r.json")


def test_safe_flat_path_rejects_directory() -> None:
    with pytest.raises(ValueError):
        safe_flat_path(Path("out"), "folder/")
