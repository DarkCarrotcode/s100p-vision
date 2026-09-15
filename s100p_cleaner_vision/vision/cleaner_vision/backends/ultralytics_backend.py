from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

from ..protocol import ModelInfo
from ..tracker import CandidateDetection


class UltralyticsBackend:
    """PC/offline backend. It is not the S100P HBM runtime."""

    def __init__(self, model_path: str | Path, *, confidence: float = 0.25, image_size: int = 640) -> None:
        from ultralytics import YOLO

        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self._model = YOLO(str(path))
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.model_info = ModelInfo(
            name=path.stem,
            version="offline-pc",
            input_width=self.image_size,
            input_height=self.image_size,
            runtime="ultralytics-pytorch",
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]:
        started = time.perf_counter_ns()
        result = self._model.predict(
            source=image,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False,
        )[0]
        candidates = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                candidates.append(CandidateDetection(
                    class_id=class_id,
                    class_name=str(self._model.names[class_id]),
                    score=float(box.conf.item()),
                    bbox_xyxy_px=xyxy,
                ))
        elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
        speed = getattr(result, "speed", {}) or {}
        preprocess = float(speed.get("preprocess", 0.0))
        inference = float(speed.get("inference", elapsed))
        postprocess = float(speed.get("postprocess", max(0.0, elapsed - preprocess - inference)))
        return candidates, {
            "preprocess": preprocess,
            "inference": inference,
            "postprocess": postprocess,
        }

