from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.audit_lost_and_found import (
    discover_records,
    integer_quantiles,
    mask_histogram,
    sequence_key,
)


def test_sequence_key_keeps_location_and_sequence() -> None:
    assert sequence_key(
        "01_Hanns_Klemm_Str_45_000007_000140_gtCoarse_labelIds.png"
    ) == "01_Hanns_Klemm_Str_45::000007"


def test_sequence_key_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unexpected LostAndFound filename"):
        sequence_key("frame_labelIds.png")


def test_discover_records_fails_closed_on_missing_asset(tmp_path: Path) -> None:
    folder = tmp_path / "train" / "01_Hanns_Klemm_Str_45"
    folder.mkdir(parents=True)
    path = folder / "01_Hanns_Klemm_Str_45_000007_000140_gtCoarse_labelIds.png"
    path.write_bytes(b"not decoded during discovery")
    with pytest.raises(FileNotFoundError, match="missing assets"):
        discover_records(tmp_path)


def test_mask_histogram_rejects_unknown_train_id(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "mask.png"
    path.write_bytes(b"placeholder")
    monkeypatch.setattr(
        "tools.audit_lost_and_found.cv2.imread",
        lambda *_args, **_kwargs: np.full((1024, 2048), 7, dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="unexpected values"):
        mask_histogram(path, allowed_values={0, 1, 2, 255})


def test_integer_quantiles_are_deterministic_nearest_lower_rank() -> None:
    values = list(range(1, 102))
    quantiles = integer_quantiles(values)
    assert quantiles["0"] == 1
    assert quantiles["50"] == 51
    assert quantiles["100"] == 101
