from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.train_goose_leaf_lraspp import LeafRecord, _validate_selection_balance


def _record(tmp_path: Path, name: str, mask: np.ndarray) -> LeafRecord:
    image = tmp_path / f"{name}.jpg"
    label = tmp_path / f"{name}.png"
    Image.new("RGB", (mask.shape[1], mask.shape[0])).save(image)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(label)
    return LeafRecord(image, label, "sequence", bool(np.any(mask == 1)))


def test_surface_balance_accepts_mixed_pixels_without_negative_frame(tmp_path: Path) -> None:
    records = [
        _record(tmp_path, "one", np.asarray([[0, 1], [1, 0]])),
        _record(tmp_path, "two", np.asarray([[1, 1], [1, 0]])),
    ]
    _validate_selection_balance(
        "validation", records, foreground_id=1, surface_role=True
    )
    with pytest.raises(ValueError, match="positive and negative frames"):
        _validate_selection_balance(
            "validation", records, foreground_id=1, surface_role=False
        )


def test_surface_balance_rejects_single_pixel_class(tmp_path: Path) -> None:
    records = [_record(tmp_path, "one", np.ones((2, 2), dtype=np.uint8))]
    with pytest.raises(ValueError, match="foreground and background pixels"):
        _validate_selection_balance(
            "validation", records, foreground_id=1, surface_role=True
        )
