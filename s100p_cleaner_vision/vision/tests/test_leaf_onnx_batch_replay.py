import json
from pathlib import Path
from types import SimpleNamespace

from cleaner_vision.leaf_onnx_batch_replay import aggregate_rows, run_batch
from cleaner_vision.protocol import ModelInfo


def test_aggregate_rows_separates_positive_and_negative_manifest_kinds() -> None:
    rows = [
        {"kind": "positive", "raw_detections": 2, "map_candidate_detections": 1,
         "leaf_total_ms": 10.0, "surface_total_ms": 20.0},
        {"kind": "negative", "raw_detections": 0, "map_candidate_detections": 0,
         "leaf_total_ms": 30.0, "surface_total_ms": 40.0},
    ]
    result = aggregate_rows(rows)
    assert result["frames"] == 2
    assert result["frames_with_raw"] == 1
    assert result["frames_with_map_candidate"] == 1
    assert result["raw_detections"] == 2
    assert result["map_candidate_detections"] == 1
    assert result["by_manifest_kind"]["positive"]["frames_with_map_candidate"] == 1
    assert result["by_manifest_kind"]["negative"]["frames_with_map_candidate"] == 0
    assert result["host_cpu_timing_ms"]["sequential_combined_mean"] == 50.0


def test_run_batch_serializes_model_info_dataclasses(tmp_path: Path, monkeypatch) -> None:
    image = tmp_path / "images" / "seq" / "frame.png.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"placeholder")
    manifest = tmp_path / "subset.json"
    manifest.write_text(json.dumps({
        "selected_count": 1, "positive_count": 1, "negative_count": 0,
        "records": [{"sequence": "seq", "stem": "frame.png", "kind": "positive",
                     "leaf_pixels": 400}],
    }), encoding="utf-8")
    fake_model = ModelInfo("fake", "v1", 640, 384, "test", "a" * 64)
    fake_backend = SimpleNamespace(model_info=fake_model)

    def fake_replay(*args, **kwargs):
        output_json = Path(args[1])
        output_overlay = Path(args[2])
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_overlay.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text("{}", encoding="utf-8")
        output_overlay.write_bytes(b"overlay")
        return {
            "detections": 1, "map_candidate_detections": 0,
            "event": {"timing_ms": {"total": 10.0}},
            "surface_gate": {"surface_timing_ms": {"total": 20.0}},
            "overlay": {"path": str(output_overlay)},
        }

    monkeypatch.setattr(
        "cleaner_vision.leaf_onnx_batch_replay.run_leaf_onnx_replay", fake_replay
    )
    result = run_batch(manifest, tmp_path / "output", leaf_backend=fake_backend,
                       surface_backend=fake_backend)
    assert result["models"]["leaf"]["name"] == "fake"
    assert result["aggregate"]["frames"] == 1
    assert (tmp_path / "output" / "batch_report.json").is_file()
