from __future__ import annotations

import pytest

from tools.extract_goose_leaf_subset import read_with_retries


class FlakyArchive:
    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def read(self, member) -> bytes:
        self.calls += 1
        if self.calls <= self.failures:
            raise OSError("truncated range response")
        return b"complete"


def test_remote_member_read_recovers_after_truncated_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tools.extract_goose_leaf_subset.time.sleep", lambda _: None)
    archive = FlakyArchive(failures=2)

    assert read_with_retries(archive, "item", attempts=3) == b"complete"
    assert archive.calls == 3


def test_remote_member_read_reraises_after_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tools.extract_goose_leaf_subset.time.sleep", lambda _: None)
    archive = FlakyArchive(failures=3)

    with pytest.raises(OSError, match="truncated"):
        read_with_retries(archive, "item", attempts=2)
