from __future__ import annotations

import math
from typing import Any

from ..protocol import ModelInfo
from ..tracker import CandidateDetection


class BinarySemanticCandidateBackend:
    """Turn a full-frame binary probability head into polygon candidates.

    The wrapped backend remains responsible for hash-bound ONNX/HBM inference.
    This adapter only performs thresholding and connected-component geometry so
    a semantic leaf head can use the normal tracking/localization/map contract.
    """

    def __init__(
        self,
        probability_backend: Any,
        *,
        class_id: int,
        class_name: str,
        confidence: float,
        minimum_component_area_px: int = 400,
        max_candidates: int = 200,
    ) -> None:
        if not isinstance(class_id, int) or isinstance(class_id, bool) or class_id < 0:
            raise ValueError("semantic candidate class_id must be nonnegative")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError("semantic candidate class_name must be nonempty")
        if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
            raise ValueError("semantic candidate confidence must be in (0, 1)")
        if minimum_component_area_px < 1 or max_candidates < 1:
            raise ValueError("semantic component limits must be positive")
        if not hasattr(probability_backend, "predict") or not hasattr(
            probability_backend, "model_info"
        ):
            raise TypeError("probability backend must expose predict and model_info")
        source = probability_backend.model_info
        self.model_info = ModelInfo(
            name=f"{source.name}-{class_name.strip()}",
            version=source.version,
            input_width=source.input_width,
            input_height=source.input_height,
            runtime=source.runtime,
            sha256=source.sha256,
        )
        self._backend = probability_backend
        self.class_id = class_id
        self.class_name = class_name.strip()
        self.confidence = float(confidence)
        self.minimum_component_area_px = int(minimum_component_area_px)
        self.max_candidates = int(max_candidates)

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]:
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("OpenCV and NumPy are required for semantic candidates") from error
        probability, timing = self._backend.predict(image)
        values = np.asarray(probability)
        if values.ndim != 2 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("semantic candidate probability must be a finite 2D array")
        if float(values.min()) < 0.0 or float(values.max()) > 1.0:
            raise ValueError("semantic candidate probability must lie in [0, 1]")
        mask = (values >= self.confidence).astype(np.uint8)
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        candidates: list[CandidateDetection] = []
        for component in range(1, count):
            area = int(stats[component, cv2.CC_STAT_AREA])
            if area < self.minimum_component_area_px:
                continue
            component_mask = (labels == component).astype(np.uint8)
            contours, _hierarchy = cv2.findContours(
                component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            simplified = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
            if len(simplified) < 3:
                continue
            left = int(stats[component, cv2.CC_STAT_LEFT])
            top = int(stats[component, cv2.CC_STAT_TOP])
            width = int(stats[component, cv2.CC_STAT_WIDTH])
            height = int(stats[component, cv2.CC_STAT_HEIGHT])
            candidates.append(CandidateDetection(
                class_id=self.class_id,
                class_name=self.class_name,
                score=float(values[labels == component].mean()),
                bbox_xyxy_px=(float(left), float(top), float(left + width), float(top + height)),
                polygon_xy_px=tuple((float(x), float(y)) for x, y in simplified),
            ))
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[: self.max_candidates], dict(timing)
