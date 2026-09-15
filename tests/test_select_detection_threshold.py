from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from tools.select_detection_threshold import predict


@dataclass
class FakeDetection:
    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]



class FakeDetector:
    def predict(self, _path: str) -> list[FakeDetection]:
        return [
            FakeDetection("litter", 0.8, (1, 2, 3, 4)),
            FakeDetection("static_obstacle", 0.9, (5, 6, 7, 8)),
        ]


def test_predict_can_filter_one_role_from_multitask_model(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8)).save(tmp_path / "frame.jpg")
    records = predict(FakeDetector(), tmp_path, prediction_label="litter")  # type: ignore[arg-type]
    assert records == [{
        "image_id": "frame",
        "label": "litter",
        "score": 0.8,
        "bbox_xyxy": [1, 2, 3, 4],
    }]
