from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tools.export_s100p_split_head import (
    load_vendor_export_module,
    parse_image_size,
    sha256,
    staged_model_path,
)


def test_parse_image_size_preserves_height_width_order() -> None:
    assert parse_image_size([384, 1024]) == (384, 1024)


@pytest.mark.parametrize("values", ([640], [384, 1024, 1280], [383, 1024], [384, 0]))
def test_parse_image_size_rejects_invalid_shapes(values: list[int]) -> None:
    with pytest.raises(ValueError):
        parse_image_size(values)


def test_sha256(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"s100p")
    assert sha256(artifact) == hashlib.sha256(b"s100p").hexdigest()


def test_vendor_module_requires_optimizer(tmp_path: Path) -> None:
    script = tmp_path / "vendor.py"
    script.write_text("value = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="modelZooOptimizer"):
        load_vendor_export_module(script)


def test_staged_model_path_is_hash_equivalent_and_cleaned(tmp_path: Path) -> None:
    source = tmp_path / "weights.pt"
    source.write_bytes(b"model-weights")
    export_root = tmp_path / "export"
    with staged_model_path(source, export_root) as staged:
        assert staged.exists()
        assert staged.read_bytes() == source.read_bytes()
        staging_directory = staged.parent
    assert not staging_directory.exists()
