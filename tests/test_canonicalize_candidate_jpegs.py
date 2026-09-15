from __future__ import annotations

from tools.canonicalize_candidate_jpegs import canonical_jpeg


def test_canonical_jpeg_appends_only_missing_eoi() -> None:
    assert canonical_jpeg(b"jpeg", ".jpg") == (b"jpeg\xff\xd9", True)
    assert canonical_jpeg(b"jpeg\xff\xd9", ".JPEG") == (b"jpeg\xff\xd9", False)
    assert canonical_jpeg(b"png", ".png") == (b"png", False)
