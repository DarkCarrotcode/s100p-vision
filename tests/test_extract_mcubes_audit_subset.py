from __future__ import annotations

import pytest

from tools.extract_mcubes_audit_subset import read_member_with_retries, select_scene_medians


def test_select_scene_medians_is_scene_stratified_and_deterministic() -> None:
    ids = [
        "outscene1208_1_0000000000",
        "outscene1208_1_0000000030",
        "outscene1208_1_0000000060",
        "outscene1208_2_0000000010",
        "outscene1208_2_0000000040",
        "outscene1209_7_0000000100",
        "outscene1209_7_0000000130",
        "outscene1210_4_0000000010",
    ]
    assert select_scene_medians(ids, 3) == [
        "outscene1208_1_0000000030",
        "outscene1209_7_0000000100",
        "outscene1210_4_0000000010",
    ]


def test_select_scene_medians_rejects_invalid_requests() -> None:
    with pytest.raises(ValueError, match="count must be positive"):
        select_scene_medians(["outscene1208_1_0000000000"], 0)
    with pytest.raises(ValueError, match="requested 2 scenes"):
        select_scene_medians(["outscene1208_1_0000000000"], 2)
    with pytest.raises(ValueError, match="unsupported MCubeS"):
        select_scene_medians(["bad"], 1)


def test_remote_member_read_retries() -> None:
    class FlakyArchive:
        calls = 0

        def read(self, member: str) -> bytes:
            self.calls += 1
            if self.calls < 3:
                raise OSError("temporary")
            return member.encode()

    archive = FlakyArchive()
    assert read_member_with_retries(archive, "ok", attempts=3) == (b"ok", 3)
    assert archive.calls == 3
