from __future__ import annotations

from pathlib import Path

from PIL import Image

from sanitation_vision.detectors import NearFieldCascadeDetector
from sanitation_vision.cli import build_parser
from sanitation_vision.types import Detection


class FakeDetector:
    def __init__(self, detections: list[Detection]):
        self.detections = detections
        self.calls = 0

    def predict(self, image_path: str) -> list[Detection]:
        self.calls += 1
        return list(self.detections)


def detection(label: str, bottom: float) -> Detection:
    return Detection(label=label, score=0.8, bbox_xyxy=(10.0, 10.0, 30.0, bottom))


def test_near_segmenter_is_skipped_for_far_search_box(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (120, 100)).save(image_path)
    search = FakeDetector([detection("litter", 40.0)])
    near = FakeDetector([detection("leaf", 80.0)])

    result = NearFieldCascadeDetector(search, near, trigger_bottom_fraction=0.6).predict(str(image_path))

    assert [item.label for item in result] == ["litter"]
    assert search.calls == 1
    assert near.calls == 0


def test_near_segmenter_runs_for_approach_box(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (120, 100)).save(image_path)
    search = FakeDetector([detection("litter", 70.0)])
    near = FakeDetector([detection("leaf", 82.0)])

    result = NearFieldCascadeDetector(search, near, trigger_bottom_fraction=0.6).predict(str(image_path))

    assert [item.label for item in result] == ["leaf"]
    assert search.calls == 1
    assert near.calls == 1


def test_unrefined_search_box_is_preserved(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    Image.new("RGB", (120, 100)).save(image_path)
    search = FakeDetector([
        Detection(label="litter", score=0.8, bbox_xyxy=(10.0, 10.0, 30.0, 70.0)),
        Detection(label="litter", score=0.7, bbox_xyxy=(80.0, 30.0, 100.0, 75.0)),
    ])
    near = FakeDetector([
        Detection(label="leaf", score=0.9, bbox_xyxy=(10.0, 10.0, 30.0, 72.0)),
    ])

    result = NearFieldCascadeDetector(search, near, trigger_bottom_fraction=0.6).predict(str(image_path))

    assert [item.label for item in result].count("leaf") == 1
    assert [item.label for item in result].count("litter") == 1


def test_infer_parser_accepts_search_leaf_and_obstacle_models() -> None:
    args = build_parser().parse_args([
        "infer",
        "--image", "frame.png",
        "--model", "search.pt",
        "--leaf-model", "leaf.pt",
        "--obstacle-model", "obstacle.pt",
        "--road-hazard-model", "hazard.pt",
        "--camera", "camera.json",
        "--output", "output",
    ])

    assert args.leaf_model == "leaf.pt"
    assert args.obstacle_model == "obstacle.pt"
    assert args.road_hazard_model == "hazard.pt"


def test_candidate_parser_contract_is_explicit() -> None:
    args = build_parser().parse_args([
        "infer",
        "--image", "frame.png",
        "--model", "candidate.pt",
        "--search-model-contract", "candidate-plitter-v1",
        "--timestamp-s", "0",
        "--candidate-thresholds", "thresholds.json",
        "--camera", "camera.json",
        "--output", "output",
    ])
    assert args.search_model_contract == "candidate-plitter-v1"
