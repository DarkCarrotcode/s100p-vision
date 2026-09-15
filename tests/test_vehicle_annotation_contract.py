from __future__ import annotations

import hashlib
import json
import sys

import pytest

from tools.vehicle_annotation_contract import (
    blind_test_coco,
    resolve_frame_splits,
    validate_manifest_images,
)
from tools.prepare_blind_test_annotation import main as prepare_blind_main


def fixture(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "train.jpg").write_bytes(b"train")
    (frames / "test.jpg").write_bytes(b"test")
    manifest = {
        "schema": "sanitation-target-capture/1",
        "dataset_fingerprint_sha256": "f" * 64,
        "frames": [
            {
                "image_id": source,
                "image": f"frames/{source}.jpg",
                "width": 16,
                "height": 12,
                "capture_group": f"group-{source}",
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
                "timestamp_s": index,
            }
            for index, source in enumerate(("train", "test"))
        ],
    }
    splits = {"group-train": "train", "group-test": "test"}
    return manifest, splits


def test_blind_contract_never_contains_development_or_model_output(tmp_path) -> None:
    manifest, splits = fixture(tmp_path)
    frame_splits = resolve_frame_splits(manifest, splits)
    package = blind_test_coco(manifest, frame_splits)

    assert [row["source_image_id"] for row in package["images"]] == ["test"]
    assert package["annotations"] == []
    assert package["info"]["model_inference_run"] is False
    assert package["info"]["model_output_embedded"] is False


def test_test_partition_is_hash_checked(tmp_path) -> None:
    manifest, splits = fixture(tmp_path)
    frame_splits = resolve_frame_splits(manifest, splits)

    assert set(
        validate_manifest_images(
            manifest, tmp_path, frame_splits, include_splits={"test"}
        )
    ) == {"test"}
    (tmp_path / "frames" / "test.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash changed"):
        validate_manifest_images(
            manifest, tmp_path, frame_splits, include_splits={"test"}
        )


def test_group_split_must_be_exact(tmp_path) -> None:
    manifest, splits = fixture(tmp_path)
    del splits["group-test"]
    with pytest.raises(ValueError, match="no split assignment"):
        resolve_frame_splits(manifest, splits)


def test_image_path_cannot_escape_capture_root(tmp_path) -> None:
    manifest, splits = fixture(tmp_path)
    manifest["frames"][1]["image"] = "../outside.jpg"
    frame_splits = resolve_frame_splits(manifest, splits)
    with pytest.raises(ValueError, match="escapes capture root"):
        validate_manifest_images(
            manifest, tmp_path, frame_splits, include_splits={"test"}
        )


def test_model_free_cli_writes_only_verified_test_images(
    tmp_path, monkeypatch, capsys
) -> None:
    manifest, splits = fixture(tmp_path)
    manifest_path = tmp_path / "dataset_manifest.json"
    splits_path = tmp_path / "group_splits.json"
    output = tmp_path / "blind_test_annotation_coco.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_blind_test_annotation",
            "--capture-manifest",
            str(manifest_path),
            "--group-splits",
            str(splits_path),
            "--output",
            str(output),
        ],
    )

    prepare_blind_main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    report = json.loads(capsys.readouterr().out)
    assert [row["source_image_id"] for row in payload["images"]] == ["test"]
    assert payload["annotations"] == []
    assert report["model_inference_run"] is False
    assert report["model_output_embedded"] is False


def test_model_free_cli_refuses_to_overwrite(tmp_path, monkeypatch) -> None:
    manifest, splits = fixture(tmp_path)
    manifest_path = tmp_path / "dataset_manifest.json"
    splits_path = tmp_path / "group_splits.json"
    output = tmp_path / "blind_test_annotation_coco.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    output.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_blind_test_annotation",
            "--capture-manifest",
            str(manifest_path),
            "--group-splits",
            str(splits_path),
            "--output",
            str(output),
        ],
    )

    with pytest.raises(SystemExit, match="Refusing to overwrite"):
        prepare_blind_main()
