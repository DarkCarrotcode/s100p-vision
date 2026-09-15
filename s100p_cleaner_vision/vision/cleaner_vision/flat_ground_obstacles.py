from __future__ import annotations

import hashlib
import time
from typing import Any

from .protocol import ModelInfo
from .tracker import CandidateDetection, bbox_iou


FUSED_OBSTACLE_CLASS_TABLE = {
    0: "static_obstacle",
    1: "dynamic_obstacle",
    2: "person",
    3: "vehicle",
    4: "animal",
}
_PRIMARY_CLASSES = {"static_obstacle": 0, "dynamic_obstacle": 1}
_AUXILIARY_CLASSES = {"person": 2, "vehicle": 3, "animal": 4}


class FlatGroundObstacleFusionBackend:
    """Fuse ROADWork static evidence with COCO moving-object evidence.

    Both models see the same frame.  A generic ROADWork dynamic box is removed
    only when it overlaps a more specific COCO moving-object box, preventing
    duplicate map inflation while retaining ROADWork-only dynamic candidates.
    This is detection evidence, not a collision-safety sensor.
    """

    class_table = FUSED_OBSTACLE_CLASS_TABLE
    hbm_jobs_per_prediction = 2

    def __init__(
        self,
        primary_backend: Any,
        auxiliary_dynamic_backend: Any,
        *,
        duplicate_iou: float = 0.50,
    ) -> None:
        if not 0.0 < duplicate_iou <= 1.0:
            raise ValueError("duplicate_iou must be in (0, 1]")
        for name, backend in (
            ("primary", primary_backend), ("auxiliary", auxiliary_dynamic_backend)
        ):
            if not hasattr(backend, "model_info") or not hasattr(backend, "predict"):
                raise TypeError(f"{name} backend must expose model_info and predict")
        first = primary_backend.model_info
        second = auxiliary_dynamic_backend.model_info
        if (first.input_width, first.input_height) != (second.input_width, second.input_height):
            raise ValueError("fused obstacle backends must have the same input size")
        digest = hashlib.sha256(
            f"{first.sha256}:{second.sha256}".encode("ascii")
        ).hexdigest()
        self.model_info = ModelInfo(
            name="flat_ground_obstacle_fusion",
            version="roadwork-static+coco-dynamic-v1",
            input_width=first.input_width,
            input_height=first.input_height,
            runtime="drobotics-hbm-fusion",
            sha256=digest,
        )
        self.primary_backend = primary_backend
        self.auxiliary_dynamic_backend = auxiliary_dynamic_backend
        self.duplicate_iou = float(duplicate_iou)
        # Existing benchmark code asks the backend's detector for an auditable
        # runtime contract.  This composite is itself that contract boundary.
        self._detector = self

    @staticmethod
    def _remap(item: CandidateDetection, class_id: int) -> CandidateDetection:
        candidate = CandidateDetection(
            class_id=class_id,
            class_name=item.class_name,
            score=item.score,
            bbox_xyxy_px=item.bbox_xyxy_px,
            polygon_xy_px=item.polygon_xy_px,
        )
        candidate.validate()
        return candidate

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]:
        started_ns = time.perf_counter_ns()
        primary, primary_timing = self.primary_backend.predict(image)
        auxiliary, auxiliary_timing = self.auxiliary_dynamic_backend.predict(image)
        unexpected_primary = sorted({row.class_name for row in primary} - set(_PRIMARY_CLASSES))
        unexpected_auxiliary = sorted({row.class_name for row in auxiliary} - set(_AUXILIARY_CLASSES))
        if unexpected_primary or unexpected_auxiliary:
            raise ValueError(
                "unexpected fused obstacle classes: "
                f"primary={unexpected_primary}, auxiliary={unexpected_auxiliary}"
            )
        specific_boxes = [row.bbox_xyxy_px for row in auxiliary]
        output = []
        for item in primary:
            if item.class_name == "dynamic_obstacle" and any(
                bbox_iou(item.bbox_xyxy_px, box) >= self.duplicate_iou
                for box in specific_boxes
            ):
                continue
            output.append(self._remap(item, _PRIMARY_CLASSES[item.class_name]))
        output.extend(
            self._remap(item, _AUXILIARY_CLASSES[item.class_name]) for item in auxiliary
        )
        output.sort(key=lambda item: item.score, reverse=True)
        required = ("preprocess", "inference", "postprocess")
        timing = {
            stage: float(primary_timing[stage]) + float(auxiliary_timing[stage])
            for stage in required
        }
        elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
        timing["total"] = max(
            elapsed_ms,
            float(primary_timing.get("total", sum(float(primary_timing[s]) for s in required)))
            + float(auxiliary_timing.get("total", sum(float(auxiliary_timing[s]) for s in required))),
            sum(timing.values()),
        )
        return output, timing

    def runtime_contract(self) -> dict[str, Any]:
        def contract(backend: Any) -> Any:
            detector = getattr(backend, "_detector", None)
            method = getattr(detector, "runtime_contract", None)
            return method() if callable(method) else None

        return {
            "schema": "cleaner.vision-flat-ground-obstacle-fusion-runtime/1.0",
            "model_name": self.model_info.name,
            "class_table": self.class_table,
            "duplicate_iou": self.duplicate_iou,
            "hbm_jobs_per_prediction": self.hbm_jobs_per_prediction,
            "primary": contract(self.primary_backend),
            "auxiliary_dynamic": contract(self.auxiliary_dynamic_backend),
            "independent_collision_sensor_required": True,
            "motion_authorized": False,
        }
