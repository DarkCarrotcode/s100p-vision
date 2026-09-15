from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sanitation_vision.cli import build_parser, process_sequence
from sanitation_vision.geometry import CameraModel
from sanitation_vision.mapping import SemanticOccupancyGrid
from sanitation_vision.tiled_mapping import TiledSemanticMap


def _write_inputs(root: Path) -> tuple[Path, Path]:
    camera = root / "camera.json"
    camera.write_text(
        json.dumps(
            CameraModel(
                640, 480, 450.0, 450.0, 320.0, 240.0, 1.0, 25.0, 15.0
            ).to_dict()
        ),
        encoding="utf-8",
    )
    manifest = root / "route.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "timestamp_s": timestamp,
                    "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0},
                    "detections": [
                        {
                            "label": "leaf",
                            "score": 0.95,
                            "bbox_xyxy": [260, 330, 360, 440],
                        }
                    ],
                }
                for timestamp in (0.0, 0.5)
            ]
        ),
        encoding="utf-8",
    )
    return camera, manifest


def test_sequence_cli_writes_run_report_plan_and_mcu_frames(tmp_path: Path) -> None:
    camera, manifest = _write_inputs(tmp_path)
    output = tmp_path / "output"
    mcu = output / "mcu_plan.bin"
    args = build_parser().parse_args(
        [
            "sequence",
            "--manifest",
            str(manifest),
            "--camera",
            str(camera),
            "--output",
            str(output),
            "--allow-unqualified-motion-profile",
            "--mcu-output",
            str(mcu),
        ]
    )
    process_sequence(args)

    report = json.loads((output / "run_report.json").read_text(encoding="utf-8"))
    assert report["schema"] == "sanitation-recorded-route-run/1"
    assert report["summary"]["frames"] == 2
    assert report["summary"]["plan"]["visited_targets"] >= 1
    assert report["target_vehicle_motion_authorized"] is False
    assert len(report["manifest_sha256"]) == 64
    assert len(report["camera_sha256"]) == 64
    assert len(report["artifacts"]["grid"]["sha256"]) == 64
    assert len(report["artifacts"]["plan"]["sha256"]) == 64
    assert len(report["artifacts"]["mcu"]["binary_sha256"]) == 64
    run_id = report.pop("run_content_id")
    assert run_id == hashlib.sha256(json.dumps(
        report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    assert mcu.is_file() and mcu.stat().st_size > 0
    assert mcu.stat().st_size % 40 == 0
    assert (output / "mcu_plan.bin.json").is_file()


def test_sequence_cli_commits_tiled_checkpoint_and_plans_from_global_lineage(tmp_path: Path) -> None:
    camera, manifest = _write_inputs(tmp_path)
    output = tmp_path / "output"
    atlas_output = tmp_path / "atlas_revision_1"
    args = build_parser().parse_args(
        [
            "sequence",
            "--manifest", str(manifest),
            "--camera", str(camera),
            "--output", str(output),
            "--global-map-output", str(atlas_output),
            "--allow-unqualified-motion-profile",
        ]
    )
    process_sequence(args)

    report = json.loads((output / "run_report.json").read_text(encoding="utf-8"))
    artifact = report["artifacts"]["global_map"]
    atlas = TiledSemanticMap.load(atlas_output)
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    local_grid = SemanticOccupancyGrid.load(str(output / "grid.npz"))
    assert artifact["lineage_id"] == atlas.lineage_id
    assert artifact["revision"] == atlas.revision == 1
    assert artifact["coverage"]["observed_cells"] > 0
    assert len(artifact["committed_windows"]) == 1
    assert artifact["confirmed_litter_catalog"]["region_count"] >= 1
    assert artifact["confirmed_litter_catalog"]["candidate_layer_excluded"] is True
    assert plan["source_map_lineage_id"] == atlas.lineage_id
    assert plan["source_map_revision"] == atlas.revision
    assert local_grid.lineage_id == atlas.lineage_id

    second_frames = json.loads(manifest.read_text(encoding="utf-8"))
    for frame in second_frames:
        frame["timestamp_s"] += 1.0
        frame["pose"]["x_m"] = 20.0
    second_manifest = tmp_path / "route_second.json"
    second_manifest.write_text(json.dumps(second_frames), encoding="utf-8")
    second_output = tmp_path / "output_second"
    atlas_second = tmp_path / "atlas_revision_2"
    second_args = build_parser().parse_args(
        [
            "sequence",
            "--manifest", str(second_manifest),
            "--camera", str(camera),
            "--output", str(second_output),
            "--global-map-input", str(atlas_output),
            "--global-map-output", str(atlas_second),
            "--allow-unqualified-motion-profile",
        ]
    )
    process_sequence(second_args)
    continued = TiledSemanticMap.load(atlas_second)
    second_plan = json.loads((second_output / "plan.json").read_text(encoding="utf-8"))
    assert continued.lineage_id == atlas.lineage_id
    assert continued.revision > atlas.revision
    assert continued.timestamp_s == pytest.approx(1.5)
    assert second_plan["source_map_lineage_id"] == continued.lineage_id
    assert second_plan["source_map_revision"] == continued.revision


def test_target_vehicle_sequence_rejects_unqualified_camera(tmp_path: Path) -> None:
    camera, manifest = _write_inputs(tmp_path)
    args = build_parser().parse_args(
        [
            "sequence",
            "--manifest",
            str(manifest),
            "--camera",
            str(camera),
            "--output",
            str(tmp_path / "output"),
            "--evidence-scope",
            "target_vehicle",
            "--require-ground-plane",
            "--allow-unqualified-motion-profile",
        ]
    )
    with pytest.raises(ValueError, match="qualified target-vehicle camera"):
        process_sequence(args)


def test_frozen_class_thresholds_drive_temporal_map_target_gate(tmp_path: Path) -> None:
    camera, manifest = _write_inputs(tmp_path)
    frames = json.loads(manifest.read_text(encoding="utf-8"))
    for frame in frames:
        frame["detections"][0]["score"] = 0.04
        frame["detections"].append(
            {
                "label": "litter",
                "score": 0.04,
                "bbox_xyxy": [400, 330, 450, 440],
            }
        )
    manifest.write_text(json.dumps(frames), encoding="utf-8")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(
        json.dumps(
            {
                "schema": "sanitation-frozen-thresholds/1",
                "selection_split": "val",
                "dataset_fingerprint_sha256": "1" * 64,
                "classes": {
                    "litter": 0.11,
                    "leaf": 0.03,
                    "static_obstacle": 0.20,
                    "dynamic_obstacle": 0.20,
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "threshold_output"
    args = build_parser().parse_args(
        [
            "sequence",
            "--manifest",
            str(manifest),
            "--camera",
            str(camera),
            "--output",
            str(output),
            "--thresholds",
            str(thresholds),
            "--allow-unqualified-motion-profile",
        ]
    )
    process_sequence(args)
    report = json.loads((output / "run_report.json").read_text(encoding="utf-8"))
    assert report["thresholds"]["litter_map_evidence"] == pytest.approx(0.06)
    assert report["thresholds"]["provenance"]["sha256"]
    assert report["summary"]["plan"]["visited_targets"] >= 1
    records = json.loads((output / "sequence_results.json").read_text(encoding="utf-8"))
    assert {row["label"] for row in records[0]["accepted"]} == {"leaf"}
