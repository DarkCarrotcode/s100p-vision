from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest
from collections import namedtuple

from tools.merge_vehicle_captures import merge_capture_manifests
from tools.prepare_vehicle_video import FINGERPRINT_SCHEMA, dataset_fingerprint, sha256_file


def source_capture(
    root: Path,
    *,
    image_id: str,
    content: bytes,
    group: str,
    session: str,
    route: str,
) -> Path:
    root.mkdir(parents=True)
    image = root / f"{image_id}.jpg"
    image.write_bytes(content)
    frame = {
        "image_id": image_id,
        "image": image.name,
        "capture_group": group,
        "capture_session": session,
        "capture_route": route,
        "camera_id": "front",
        "source_video_sha256": hashlib.sha256(f"video-{image_id}".encode()).hexdigest(),
        "split": "unassigned",
        "conditions": ["day"],
        "width": 10,
        "height": 10,
        "timestamp_s": 0.0,
        "sha256": sha256_file(image),
    }
    payload = {
        "schema": "sanitation-target-capture/1",
        "capture": {"session": session, "route": route, "camera_id": "front"},
        "dataset_fingerprint_sha256": dataset_fingerprint([frame]),
        "dataset_fingerprint_schema": FINGERPRINT_SCHEMA,
        "frames": [frame],
    }
    manifest = root / "dataset_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_merger_preserves_independent_provenance_and_copies_frames(tmp_path: Path) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"first", group="g1", session="day1", route="r1"
    )
    second = source_capture(
        tmp_path / "two", image_id="b", content=b"second", group="g2", session="day2", route="r2"
    )
    output = tmp_path / "merged"
    payload = merge_capture_manifests([first, second], output)
    assert payload["manifest_kind"] == "merged_independent_captures"
    assert payload["capture"]["sessions"] == ["day1", "day2"]
    assert payload["capture"]["routes"] == ["r1", "r2"]
    assert len(payload["videos"]) == 2
    assert payload["storage_preflight"]["source_frame_bytes"] == len(b"firstsecond")
    assert payload["storage_preflight"]["minimum_free_reserve_bytes"] == 2 * 1024**3
    assert all((output / row["image"]).is_file() for row in payload["frames"])
    assert json.loads((output / "dataset_manifest.json").read_text())["dataset_fingerprint_sha256"] == dataset_fingerprint(payload["frames"])


def test_merger_rejects_duplicate_image_content_transactionally(tmp_path: Path) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"same", group="g1", session="day1", route="r1"
    )
    second = source_capture(
        tmp_path / "two", image_id="b", content=b"same", group="g2", session="day2", route="r2"
    )
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="duplicate image content"):
        merge_capture_manifests([first, second], output)
    assert not output.exists()


def test_merger_requires_multiple_source_manifests(tmp_path: Path) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"first", group="g1", session="day1", route="r1"
    )
    with pytest.raises(ValueError, match="at least two"):
        merge_capture_manifests([first], tmp_path / "merged")


def test_merger_rejects_invalid_space_reserve(tmp_path: Path) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"first", group="g1",
        session="day1", route="r1",
    )
    second = source_capture(
        tmp_path / "two", image_id="b", content=b"second", group="g2",
        session="day2", route="r2",
    )
    with pytest.raises(ValueError, match="minimum_free_bytes"):
        merge_capture_manifests(
            [first, second], tmp_path / "merged", minimum_free_bytes=-1,
        )


def test_merger_rejects_provenance_changed_after_source_fingerprint(tmp_path: Path) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"first", group="g1", session="day1", route="r1"
    )
    second = source_capture(
        tmp_path / "two", image_id="b", content=b"second", group="g2", session="day2", route="r2"
    )
    payload = json.loads(first.read_text(encoding="utf-8"))
    payload["frames"][0]["capture_route"] = "changed-after-freeze"
    first.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="fingerprint does not match"):
        merge_capture_manifests([first, second], output)
    assert not output.exists()


def test_merger_fails_before_staging_when_space_reserve_would_be_violated(
    tmp_path: Path, monkeypatch
) -> None:
    first = source_capture(
        tmp_path / "one", image_id="a", content=b"first", group="g1",
        session="day1", route="r1",
    )
    second = source_capture(
        tmp_path / "two", image_id="b", content=b"second", group="g2",
        session="day2", route="r2",
    )
    DiskUsage = namedtuple("DiskUsage", "total used free")
    monkeypatch.setattr(
        "tools.merge_vehicle_captures.shutil.disk_usage",
        lambda _path: DiskUsage(100, 90, 10),
    )
    output = tmp_path / "merged"
    with pytest.raises(ValueError, match="insufficient free space"):
        merge_capture_manifests(
            [first, second], output, minimum_free_bytes=1,
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".merged.merge-*"))
