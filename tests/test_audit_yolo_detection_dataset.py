from __future__ import annotations

from pathlib import Path

import pytest

from tools.audit_yolo_detection_dataset import parse_rows


def test_detection_parser_accepts_finite_normalized_box(tmp_path: Path) -> None:
    label = tmp_path / "label.txt"
    label.write_text("3 0.5 0.5 0.4 0.2\n", encoding="utf-8")
    assert parse_rows(label, 4) == [(3, 0.5, 0.5, 0.4, 0.2)]


def test_detection_parser_rejects_box_outside_image(tmp_path: Path) -> None:
    label = tmp_path / "label.txt"
    label.write_text("0 0.05 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="starts outside"):
        parse_rows(label, 4)
