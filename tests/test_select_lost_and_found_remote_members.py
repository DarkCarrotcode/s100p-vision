from __future__ import annotations

import pytest

from tools.select_lost_and_found_remote_members import select_members


def test_select_members_rejects_unknown_split(tmp_path) -> None:
    with pytest.raises(ValueError, match="source split"):
        select_members(tmp_path, tmp_path / "directory", "validation")
