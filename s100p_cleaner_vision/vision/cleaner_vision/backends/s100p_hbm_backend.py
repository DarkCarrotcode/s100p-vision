from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable

from ..protocol import ModelInfo
from ..tracker import CandidateDetection


class S100PHbmBackend:
    """Adapter from the validated S100P HBM decoder to cleaner-vision.

    ``sanitation_vision`` is loaded only when this backend is selected.  It is
    deployed inside the independent cleaner-vision environment and never into
    the accepted cleaner-ai Python environment.  A detector can be injected in
    tests so the protocol adapter remains testable without board libraries.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: Iterable[str],
        confidence: float,
        nms_iou: float = 0.55,
        segmentation: bool = False,
        letterbox_pad_value: int = 127,
        included_class_names: Iterable[str] | None = None,
        max_detections: int = 300,
        detector: Any | None = None,
    ) -> None:
        path = Path(model_path).resolve()
        names = tuple(str(name).strip() for name in class_names)
        if not names or any(not name for name in names):
            raise ValueError("class_names must contain non-empty names")
        if len(set(names)) != len(names):
            raise ValueError("class_names must be unique")
        included = (
            tuple(str(name).strip() for name in included_class_names)
            if included_class_names is not None else names
        )
        if not included or len(set(included)) != len(included) or any(
            name not in names for name in included
        ):
            raise ValueError("included_class_names must be a unique non-empty subset")
        if detector is None:
            if not path.is_file():
                raise FileNotFoundError(path)
            from ..vendor_runtime.detectors import S100PHbmDetector

            detector = S100PHbmDetector(
                str(path),
                class_names=names,
                confidence=confidence,
                iou=nms_iou,
                segmentation=segmentation,
                letterbox_pad_value=letterbox_pad_value,
                included_class_ids=tuple(names.index(name) for name in included),
                max_detections=max_detections,
            )
        if not hasattr(detector, "predict_with_timing"):
            raise TypeError("HBM detector must expose predict_with_timing")
        self._detector = detector
        self.class_names = names
        self.included_class_names = included
        self.class_table = {index: name for index, name in enumerate(names)}
        self._class_ids = {name: index for index, name in self.class_table.items()}

        width = int(getattr(detector, "input_width"))
        height = int(getattr(detector, "input_height"))
        if width <= 0 or height <= 0:
            raise ValueError("HBM detector input dimensions must be positive")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            version = "s100p-hbm-file"
        else:
            # Only injected tests may use a non-file model path.  It can never
            # be confused with a deployable artifact because the digest says so.
            digest = "0" * 64
            version = "injected-test-runtime"
        self.model_info = ModelInfo(
            name=path.stem,
            version=version,
            input_width=width,
            input_height=height,
            runtime="drobotics-hbm-runtime",
            sha256=digest,
        )

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]:
        if not isinstance(image, (str, Path)):
            raise TypeError("S100P HBM backend currently requires an image path")
        detections, timing = self._detector.predict_with_timing(str(image))
        candidates: list[CandidateDetection] = []
        for detection in detections:
            label = str(detection.label)
            if label not in self._class_ids:
                raise ValueError(f"HBM detector returned undeclared class {label!r}")
            bbox = tuple(float(value) for value in detection.bbox_xyxy)
            if len(bbox) != 4:
                raise ValueError("HBM detector returned an invalid bbox")
            x1, y1, x2, y2 = bbox
            # OpenCV contours use integer pixel coordinates while decoded boxes
            # remain sub-pixel floats.  Flooring a contour coordinate can put it
            # less than one pixel outside the corresponding float box.  Clamp
            # that representation-only discrepancy here; CandidateDetection
            # still rejects non-finite or otherwise invalid geometry below.
            polygon = tuple(
                (
                    min(max(float(point[0]), x1), x2),
                    min(max(float(point[1]), y1), y2),
                )
                for point in getattr(detection, "polygon", ())
            )
            candidate = CandidateDetection(
                class_id=self._class_ids[label],
                class_name=label,
                score=float(detection.score),
                bbox_xyxy_px=bbox,
                polygon_xy_px=polygon,
            )
            candidate.validate()
            candidates.append(candidate)
        required = {"preprocess", "inference", "postprocess"}
        if not isinstance(timing, dict) or not required.issubset(timing):
            raise ValueError("HBM detector returned an incomplete timing record")
        normalized_timing = {name: float(timing[name]) for name in required}
        normalized_timing["total"] = float(
            timing.get("total", sum(normalized_timing.values()))
        )
        if any(value < 0.0 for value in normalized_timing.values()):
            raise ValueError("HBM detector timing values must be nonnegative")
        if normalized_timing["total"] < sum(
            normalized_timing[name] for name in required
        ) - 1e-6:
            raise ValueError("HBM detector total timing cannot be smaller than its stages")
        return candidates, normalized_timing
