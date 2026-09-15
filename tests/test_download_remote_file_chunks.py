import pytest

from tools.download_remote_file_chunks import chunk_ranges


def test_chunk_ranges_cover_suffix_exactly_once() -> None:
    assert chunk_ranges(3, 13, 4) == [(3, 6), (7, 10), (11, 12)]


@pytest.mark.parametrize("prefix,total,chunk", [(0, 10, 2), (10, 10, 2), (1, 10, 0)])
def test_chunk_ranges_reject_invalid_contract(prefix: int, total: int, chunk: int) -> None:
    with pytest.raises(ValueError):
        chunk_ranges(prefix, total, chunk)
