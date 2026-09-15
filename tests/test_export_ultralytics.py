from __future__ import annotations

import pytest

from tools.export_ultralytics import parse_image_size


def test_parse_image_size_supports_square_and_rectangular() -> None:
    assert parse_image_size([640]) == 640
    assert parse_image_size([384, 1024]) == (384, 1024)


def test_parse_image_size_rejects_non_stride_aligned_shape() -> None:
    with pytest.raises(ValueError, match="multiples of 32"):
        parse_image_size([385, 1024])
