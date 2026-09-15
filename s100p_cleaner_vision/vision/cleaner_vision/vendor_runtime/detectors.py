from __future__ import annotations

from pathlib import Path
import time
from typing import Protocol

import numpy as np

from .types import Detection
from .taxonomy import normalize_label


def fractional_crop(
    image: np.ndarray,
    crop: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, int, int]:
    if crop is None:
        return image, 0, 0
    if image.ndim not in {2, 3}:
        raise ValueError("source image must be two- or three-dimensional")
    x0f, y0f, x1f, y1f = map(float, crop)
    if not (0.0 <= x0f < x1f <= 1.0 and 0.0 <= y0f < y1f <= 1.0):
        raise ValueError("source crop fractions must form an in-bounds xyxy box")
    height, width = image.shape[:2]
    x0 = int(round(x0f * width))
    y0 = int(round(y0f * height))
    x1 = int(round(x1f * width))
    y1 = int(round(y1f * height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("source crop becomes empty at the current image resolution")
    return image[y0:y1, x0:x1].copy(), x0, y0


def translate_detection(detection: Detection, offset_x: int, offset_y: int) -> Detection:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return Detection(
        label=detection.label,
        score=detection.score,
        bbox_xyxy=(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
        polygon=tuple((x + offset_x, y + offset_y) for x, y in detection.polygon),
        track_id=detection.track_id,
        dynamic=detection.dynamic,
    )


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def merged_class_nms(detections: list[Detection], iou_threshold: float = 0.60) -> list[Detection]:
    """Remove duplicates created when a fine taxonomy is collapsed."""
    kept: list[Detection] = []
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        if any(other.label == detection.label and _iou(other.bbox_xyxy, detection.bbox_xyxy) >= iou_threshold for other in kept):
            continue
        kept.append(detection)
    return kept


def letterbox_parameters(
    image_width: int,
    image_height: int,
    input_width: int = 640,
    input_height: int = 640,
) -> tuple[float, int, int]:
    """Return the scale and integer left/top padding used by the RDK sample."""
    if min(image_width, image_height, input_width, input_height) <= 0:
        raise ValueError("image and input dimensions must be positive")
    scale = min(input_height / image_height, input_width / image_width)
    resized_width = int(image_width * scale)
    resized_height = int(image_height * scale)
    return scale, (input_width - resized_width) // 2, (input_height - resized_height) // 2


def _stable_sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _stable_softmax(values: np.ndarray, axis: int) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=axis, keepdims=True)


def _leaf_probability_to_detections(
    probability: np.ndarray,
    *,
    confidence: float,
    minimum_component_area_px: int,
) -> list[Detection]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for semantic leaf inference") from error
    if probability.ndim != 2 or not np.all(np.isfinite(probability)):
        raise ValueError("semantic leaf probability must be a finite 2D array")
    mask = (probability >= confidence).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    detections: list[Detection] = []
    for component in range(1, component_count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < minimum_component_area_px:
            continue
        component_mask = (labels == component).astype(np.uint8)
        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        simplified = cv2.approxPolyDP(contour, 1.5, closed=True).reshape(-1, 2)
        if len(simplified) < 3:
            continue
        left = int(stats[component, cv2.CC_STAT_LEFT])
        top = int(stats[component, cv2.CC_STAT_TOP])
        width = int(stats[component, cv2.CC_STAT_WIDTH])
        height = int(stats[component, cv2.CC_STAT_HEIGHT])
        score = float(probability[labels == component].mean())
        detections.append(
            Detection(
                label="leaf",
                score=score,
                bbox_xyxy=(
                    float(left),
                    float(top),
                    float(left + width),
                    float(top + height),
                ),
                polygon=tuple(
                    (float(point[0]), float(point[1])) for point in simplified
                ),
            )
        )
    return sorted(detections, key=lambda item: item.score, reverse=True)


def _nms_indices(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    while order.size:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        left = np.maximum(boxes[current, 0], boxes[rest, 0])
        top = np.maximum(boxes[current, 1], boxes[rest, 1])
        right = np.minimum(boxes[current, 2], boxes[rest, 2])
        bottom = np.minimum(boxes[current, 3], boxes[rest, 3])
        intersection = np.maximum(0.0, right - left) * np.maximum(0.0, bottom - top)
        area_current = max(0.0, boxes[current, 2] - boxes[current, 0]) * max(
            0.0, boxes[current, 3] - boxes[current, 1]
        )
        areas_rest = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(
            0.0, boxes[rest, 3] - boxes[rest, 1]
        )
        union = area_current + areas_rest - intersection
        ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = rest[ious < iou_threshold]
    return kept


def decode_drobotics_yolo11(
    outputs: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    image_width: int,
    image_height: int,
    class_names: tuple[str, ...] = ("litter",),
    confidence: float = 0.11,
    nms_iou: float = 0.55,
    input_width: int = 640,
    input_height: int = 640,
    strides: tuple[int, ...] = (8, 16, 32),
    reg_max: int = 16,
    included_class_ids: tuple[int, ...] | None = None,
    max_detections: int = 300,
) -> list[Detection]:
    """Decode the D-Robotics `[class, DFL box] x 3` floating outputs.

    HBM runtimes must first dequantize output tensors according to their scale
    metadata. This function then converts the six NHWC tensors into the common
    Detection contract used by mapping and planning.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if not 0.0 < nms_iou < 1.0:
        raise ValueError("nms_iou must be between zero and one")
    if len(outputs) != 2 * len(strides):
        raise ValueError(f"expected {2 * len(strides)} outputs, got {len(outputs)}")
    if not class_names:
        raise ValueError("at least one class name is required")
    if max_detections < 1:
        raise ValueError("max_detections must be positive")
    active_ids = np.asarray(
        included_class_ids if included_class_ids is not None else range(len(class_names)),
        dtype=np.int64,
    )
    if (
        active_ids.size == 0
        or len(set(int(value) for value in active_ids)) != active_ids.size
        or int(active_ids.min()) < 0
        or int(active_ids.max()) >= len(class_names)
    ):
        raise ValueError("included_class_ids must be unique in-range class indices")

    raw_threshold = float(np.log(confidence / (1.0 - confidence)))
    weights = np.arange(reg_max, dtype=np.float32)
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    for scale_index, stride in enumerate(strides):
        cls_output = np.asarray(outputs[2 * scale_index], dtype=np.float32)
        box_output = np.asarray(outputs[2 * scale_index + 1], dtype=np.float32)
        expected_height = input_height // stride
        expected_width = input_width // stride
        expected_cls_shape = (1, expected_height, expected_width, len(class_names))
        expected_box_shape = (1, expected_height, expected_width, 4 * reg_max)
        if cls_output.shape != expected_cls_shape:
            raise ValueError(f"class output {scale_index} is {cls_output.shape}, expected {expected_cls_shape}")
        if box_output.shape != expected_box_shape:
            raise ValueError(f"box output {scale_index} is {box_output.shape}, expected {expected_box_shape}")
        classes = cls_output.reshape(-1, len(class_names))
        boxes = box_output.reshape(-1, 4 * reg_max)
        active_logits = classes[:, active_ids]
        max_logits = active_logits.max(axis=1)
        selected = np.flatnonzero(max_logits >= raw_threshold)
        if not selected.size:
            continue
        class_ids = active_ids[active_logits[selected].argmax(axis=1)]
        scores = _stable_sigmoid(max_logits[selected])
        distributions = boxes[selected].reshape(-1, 4, reg_max)
        distances = (_stable_softmax(distributions, axis=2) * weights).sum(axis=2)
        grid_x, grid_y = np.meshgrid(
            np.arange(expected_width, dtype=np.float32) + 0.5,
            np.arange(expected_height, dtype=np.float32) + 0.5,
        )
        grid = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)[selected]
        decoded = np.concatenate((grid - distances[:, :2], grid + distances[:, 2:]), axis=1)
        all_boxes.append(decoded * float(stride))
        all_scores.append(scores)
        all_ids.append(class_ids)

    if not all_boxes:
        return []
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    class_ids = np.concatenate(all_ids, axis=0)
    scale, shift_x, shift_y = letterbox_parameters(
        image_width, image_height, input_width, input_height
    )
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - shift_x) / scale
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - shift_y) / scale
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0.0, float(image_width))
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0.0, float(image_height))

    detections: list[Detection] = []
    for class_id, class_name in enumerate(class_names):
        selected = np.flatnonzero(class_ids == class_id)
        for relative_index in _nms_indices(
            boxes[selected], scores[selected], nms_iou
        )[:max_detections]:
            index = int(selected[relative_index])
            x1, y1, x2, y2 = (float(value) for value in boxes[index])
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    label=normalize_label(class_name),
                    score=float(scores[index]),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
    return sorted(detections, key=lambda item: item.score, reverse=True)


def decode_drobotics_yolo11_segment(
    outputs: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    image_width: int,
    image_height: int,
    class_names: tuple[str, ...] = ("leaf",),
    confidence: float = 0.10,
    nms_iou: float = 0.55,
    mask_threshold: float = 0.50,
    input_width: int = 640,
    input_height: int = 640,
    strides: tuple[int, ...] = (8, 16, 32),
    reg_max: int = 16,
    mask_channels: int = 32,
    included_class_ids: tuple[int, ...] | None = None,
    max_detections: int = 300,
) -> list[Detection]:
    """Decode D-Robotics `[class, DFL box, coefficient] x 3 + prototype` outputs."""
    if len(outputs) != 3 * len(strides) + 1:
        raise ValueError(f"expected {3 * len(strides) + 1} outputs, got {len(outputs)}")
    if not 0.0 < confidence < 1.0 or not 0.0 < mask_threshold < 1.0:
        raise ValueError("confidence and mask_threshold must be between zero and one")
    if not 0.0 < nms_iou < 1.0:
        raise ValueError("nms_iou must be between zero and one")
    if not class_names:
        raise ValueError("at least one class name is required")
    if max_detections < 1:
        raise ValueError("max_detections must be positive")
    active_ids = np.asarray(
        included_class_ids if included_class_ids is not None else range(len(class_names)),
        dtype=np.int64,
    )
    if (
        active_ids.size == 0
        or len(set(int(value) for value in active_ids)) != active_ids.size
        or int(active_ids.min()) < 0
        or int(active_ids.max()) >= len(class_names)
    ):
        raise ValueError("included_class_ids must be unique in-range class indices")
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("OpenCV is required for segmentation polygon decoding") from error

    raw_threshold = float(np.log(confidence / (1.0 - confidence)))
    raw_mask_threshold = float(np.log(mask_threshold / (1.0 - mask_threshold)))
    weights = np.arange(reg_max, dtype=np.float32)
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    all_coefficients: list[np.ndarray] = []
    for scale_index, stride in enumerate(strides):
        height = input_height // stride
        width = input_width // stride
        cls_output = np.asarray(outputs[3 * scale_index], dtype=np.float32)
        box_output = np.asarray(outputs[3 * scale_index + 1], dtype=np.float32)
        coefficient_output = np.asarray(outputs[3 * scale_index + 2], dtype=np.float32)
        expected = (
            (1, height, width, len(class_names)),
            (1, height, width, 4 * reg_max),
            (1, height, width, mask_channels),
        )
        actual = (cls_output.shape, box_output.shape, coefficient_output.shape)
        if actual != expected:
            raise ValueError(f"scale {scale_index} outputs are {actual}, expected {expected}")
        classes = cls_output.reshape(-1, len(class_names))
        boxes = box_output.reshape(-1, 4 * reg_max)
        coefficients = coefficient_output.reshape(-1, mask_channels)
        active_logits = classes[:, active_ids]
        max_logits = active_logits.max(axis=1)
        selected = np.flatnonzero(max_logits >= raw_threshold)
        if not selected.size:
            continue
        distributions = boxes[selected].reshape(-1, 4, reg_max)
        distances = (_stable_softmax(distributions, axis=2) * weights).sum(axis=2)
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32) + 0.5,
            np.arange(height, dtype=np.float32) + 0.5,
        )
        grid = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)[selected]
        all_boxes.append(
            np.concatenate((grid - distances[:, :2], grid + distances[:, 2:]), axis=1)
            * float(stride)
        )
        all_scores.append(_stable_sigmoid(max_logits[selected]))
        all_ids.append(active_ids[active_logits[selected].argmax(axis=1)])
        all_coefficients.append(coefficients[selected])
    if not all_boxes:
        return []

    input_boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    class_ids = np.concatenate(all_ids, axis=0)
    coefficients = np.concatenate(all_coefficients, axis=0)
    proto = np.asarray(outputs[-1], dtype=np.float32)
    if proto.ndim != 4 or proto.shape[0] != 1 or proto.shape[3] != mask_channels:
        raise ValueError(f"prototype output has invalid shape {proto.shape}")
    proto_height, proto_width = proto.shape[1:3]
    if (proto_height, proto_width) != (input_height // 4, input_width // 4):
        raise ValueError(
            f"prototype spatial shape {(proto_height, proto_width)} does not match input / 4"
        )

    scale, shift_x, shift_y = letterbox_parameters(
        image_width, image_height, input_width, input_height
    )
    resized_width = int(image_width * scale)
    resized_height = int(image_height * scale)
    boxes = input_boxes.copy()
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - shift_x) / scale
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - shift_y) / scale
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0.0, float(image_width))
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0.0, float(image_height))

    detections: list[Detection] = []
    for class_id, class_name in enumerate(class_names):
        selected = np.flatnonzero(class_ids == class_id)
        for relative_index in _nms_indices(
            input_boxes[selected], scores[selected], nms_iou
        )[:max_detections]:
            index = int(selected[relative_index])
            x1, y1, x2, y2 = (float(value) for value in boxes[index])
            if x2 <= x1 or y2 <= y1:
                continue
            mask_logits = np.tensordot(proto[0], coefficients[index], axes=([2], [0]))
            x1p, y1p, x2p, y2p = input_boxes[index]
            left = max(0, min(proto_width, int(np.floor(x1p * proto_width / input_width))))
            top = max(0, min(proto_height, int(np.floor(y1p * proto_height / input_height))))
            right = max(0, min(proto_width, int(np.ceil(x2p * proto_width / input_width))))
            bottom = max(0, min(proto_height, int(np.ceil(y2p * proto_height / input_height))))
            cropped = np.zeros_like(mask_logits, dtype=np.uint8)
            if right > left and bottom > top:
                cropped[top:bottom, left:right] = (
                    mask_logits[top:bottom, left:right] > raw_mask_threshold
                ).astype(np.uint8)
            input_mask = cv2.resize(cropped, (input_width, input_height), interpolation=cv2.INTER_NEAREST)
            unpadded = input_mask[
                shift_y : shift_y + resized_height,
                shift_x : shift_x + resized_width,
            ]
            original_mask = cv2.resize(
                unpadded, (image_width, image_height), interpolation=cv2.INTER_NEAREST
            )
            # Prototype-space crops are quantized to 1/4 input resolution and
            # may expand by one cell after resizing. Enforce the final decoded
            # box again in original-image coordinates before contour extraction.
            box_left = max(0, min(image_width, int(np.floor(x1))))
            box_top = max(0, min(image_height, int(np.floor(y1))))
            box_right = max(0, min(image_width, int(np.ceil(x2))))
            box_bottom = max(0, min(image_height, int(np.ceil(y2))))
            bounded_mask = np.zeros_like(original_mask)
            bounded_mask[box_top:box_bottom, box_left:box_right] = original_mask[
                box_top:box_bottom, box_left:box_right
            ]
            contours, _ = cv2.findContours(
                bounded_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            polygon: tuple[tuple[float, float], ...] = ()
            if contours:
                contour = max(contours, key=cv2.contourArea)
                simplified = cv2.approxPolyDP(contour, 1.5, closed=True).reshape(-1, 2)
                if len(simplified) >= 3:
                    polygon = tuple((float(px), float(py)) for px, py in simplified)
            detections.append(
                Detection(
                    label=normalize_label(class_name),
                    score=float(scores[index]),
                    bbox_xyxy=(x1, y1, x2, y2),
                    polygon=polygon,
                )
            )
    return sorted(detections, key=lambda item: item.score, reverse=True)


class Detector(Protocol):
    def predict(self, image_path: str) -> list[Detection]: ...


class CompositeDetector:
    """Combine specialized detectors behind the common Detection contract."""

    def __init__(self, detectors: list[Detector], *, iou: float = 0.60):
        if not detectors:
            raise ValueError("at least one detector is required")
        self.detectors = detectors
        self.iou = iou

    def predict(self, image_path: str) -> list[Detection]:
        detections = [item for detector in self.detectors for item in detector.predict(image_path)]
        return merged_class_nms(detections, self.iou)


class LabelMappingDetector:
    """Apply an explicit source-to-runtime role map after model inference.

    This is intentionally strict by default.  A source such as pLitterStreet
    must map Plastic/Face mask/Pile to candidate roles and Trash bin to an
    obstacle; an unexpected class cannot silently inherit a cleaning action.
    """

    def __init__(self, detector: Detector, label_map: dict[str, str], *, strict: bool = True):
        if not label_map:
            raise ValueError("label_map must not be empty")
        self.detector = detector
        self.label_map = {
            normalize_label(str(source)): normalize_label(str(target))
            for source, target in label_map.items()
        }
        if any(not source or not target for source, target in self.label_map.items()):
            raise ValueError("label_map keys and values must be non-empty")
        self.strict = bool(strict)

    def predict(self, image_path: str) -> list[Detection]:
        mapped = []
        for detection in self.detector.predict(image_path):
            source = normalize_label(detection.label)
            if source not in self.label_map:
                if self.strict:
                    raise ValueError(f"unmapped detector label: {source}")
                target = source
            else:
                target = self.label_map[source]
            mapped.append(Detection(
                label=target,
                score=detection.score,
                bbox_xyxy=detection.bbox_xyxy,
                polygon=detection.polygon,
                track_id=detection.track_id,
                dynamic=detection.dynamic,
            ))
        return mapped


class NearFieldCascadeDetector:
    """Run a light search detector first and gate a near-field segmenter.

    The bottom-of-image trigger is a calibration-free fallback. On the vehicle,
    set it from the camera model so the threshold corresponds to the configured
    metric approach range. The cascade keeps the more expensive mask network
    idle while no candidate has entered the cleaning approach region.
    """

    def __init__(
        self,
        search_detector: Detector,
        near_segmenter: Detector,
        *,
        trigger_bottom_fraction: float = 0.60,
        iou: float = 0.60,
    ):
        if not 0.0 < trigger_bottom_fraction <= 1.0:
            raise ValueError("trigger_bottom_fraction must be in (0, 1]")
        self.search_detector = search_detector
        self.near_segmenter = near_segmenter
        self.trigger_bottom_fraction = trigger_bottom_fraction
        self.iou = iou

    def predict(self, image_path: str) -> list[Detection]:
        search = self.search_detector.predict(image_path)
        if not search:
            return []
        try:
            from PIL import Image

            with Image.open(image_path) as image:
                image_height = image.height
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read image size for near-field cascade: {image_path}") from error
        trigger_y = self.trigger_bottom_fraction * image_height
        should_refine = any(item.bbox_xyxy[3] >= trigger_y for item in search)
        if not should_refine:
            return search
        refined = self.near_segmenter.predict(image_path)
        # A refined leaf mask replaces its coarse SEARCH box even when the
        # normalized labels differ (leaf vs litter). Keeping both would count
        # one physical target as two observations in the semantic grid.
        unmatched_search = [
            item for item in search
            if not any(_iou(item.bbox_xyxy, detail.bbox_xyxy) >= self.iou for detail in refined)
        ]
        return merged_class_nms(refined + unmatched_search, self.iou)


class UltralyticsDetector:
    """Optional training-host adapter for Ultralytics PT/ONNX models.

    The core mapping package intentionally does not depend on torch. On the
    S100P this adapter is replaced by the official hbm_runtime/C++ front end,
    while keeping the Detection contract unchanged.
    """

    def __init__(
        self,
        model_path: str,
        *,
        confidence: float = 0.35,
        iou: float = 0.55,
        image_size: int = 640,
        max_detections: int = 300,
        source_crop_fraction: tuple[float, float, float, float] | None = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Ultralytics is optional. Install with: pip install -e .[train]") from error
        if not Path(model_path).exists() and any(sep in model_path for sep in ("/", "\\")):
            raise FileNotFoundError(model_path)
        self.model = YOLO(model_path)
        raw_names = dict(self.model.names)
        self.class_names = tuple(
            normalize_label(str(raw_names[index])) for index in sorted(raw_names)
        )
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.max_detections = max_detections
        if source_crop_fraction is not None:
            fractional_crop(np.zeros((2, 2), dtype=np.uint8), source_crop_fraction)
        self.source_crop_fraction = source_crop_fraction

    def predict(self, image_path: str) -> list[Detection]:
        source: str | np.ndarray = image_path
        offset_x = offset_y = 0
        if self.source_crop_fraction is not None:
            import cv2

            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot read image for cropped inference: {image_path}")
            source, offset_x, offset_y = fractional_crop(
                image, self.source_crop_fraction
            )
        result = self.model.predict(
            source=source, conf=self.confidence, iou=self.iou,
            imgsz=self.image_size, max_det=self.max_detections, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None:
            return []
        polygons = result.masks.xy if result.masks is not None else []
        names = result.names
        detections = []
        for index in range(len(boxes)):
            class_id = int(boxes.cls[index].item())
            polygon: tuple[tuple[float, float], ...] = ()
            if index < len(polygons):
                points = np.asarray(polygons[index], dtype=float)
                polygon = tuple((float(p[0]), float(p[1])) for p in points)
            detection = Detection(
                label=normalize_label(str(names[class_id])),
                score=float(boxes.conf[index].item()),
                bbox_xyxy=tuple(float(v) for v in boxes.xyxy[index].tolist()),  # type: ignore[arg-type]
                polygon=polygon,
            )
            detections.append(translate_detection(detection, offset_x, offset_y))
        return merged_class_nms(detections, self.iou)


class OnnxLeafCoverageDetector:
    """Fixed-shape semantic leaf-coverage ONNX adapter for host validation.

    The model emits two NCHW logits (background, leaf). Connected leaf regions
    are converted into the same polygon Detection contract used by the map.
    This adapter is intentionally distinct from the YOLO instance decoder and
    does not claim S100P HBM compatibility.
    """

    def __init__(
        self,
        model_path: str,
        *,
        confidence: float = 0.30,
        minimum_component_area_px: int = 64,
        max_detections: int = 500,
        runtime=None,
    ):
        if not 0.0 < confidence < 1.0:
            raise ValueError("semantic leaf confidence must be between zero and one")
        if minimum_component_area_px < 1 or max_detections < 1:
            raise ValueError("semantic leaf component/max detection limits must be positive")
        model = Path(model_path)
        if runtime is None:
            if not model.is_file():
                raise FileNotFoundError(model)
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("ONNX Runtime is required for semantic leaf inference") from error
            runtime = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        inputs = list(runtime.get_inputs())
        outputs = list(runtime.get_outputs())
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("semantic leaf model must expose exactly one input and one output")
        input_shape = tuple(inputs[0].shape)
        output_shape = tuple(outputs[0].shape)
        if (
            len(input_shape) != 4
            or input_shape[:2] != (1, 3)
            or not all(isinstance(value, int) and value > 0 for value in input_shape)
        ):
            raise ValueError(f"invalid semantic leaf input shape: {input_shape}")
        if output_shape != (1, 2, input_shape[2], input_shape[3]):
            raise ValueError(
                f"invalid semantic leaf output shape: {output_shape}; expected "
                f"{(1, 2, input_shape[2], input_shape[3])}"
            )
        self.runtime = runtime
        self.input_name = str(inputs[0].name)
        self.output_name = str(outputs[0].name)
        self.input_height = int(input_shape[2])
        self.input_width = int(input_shape[3])
        self.input_type = str(getattr(inputs[0], "type", "unknown"))
        self.output_type = str(getattr(outputs[0], "type", "unknown"))
        self.confidence = float(confidence)
        self.minimum_component_area_px = int(minimum_component_area_px)
        self.max_detections = int(max_detections)

    def runtime_contract(self) -> dict:
        return {
            "schema": "sanitation-onnx-semantic-runtime-contract/1",
            "task": "leaf_coverage_semantic_segmentation",
            "input": {
                "name": self.input_name,
                "shape": [1, 3, self.input_height, self.input_width],
                "dtype": self.input_type,
                "semantics": "RGB float32 NCHW in [0,1]; ImageNet normalization is embedded in the graph",
            },
            "output": {
                "name": self.output_name,
                "shape": [1, 2, self.input_height, self.input_width],
                "dtype": self.output_type,
                "semantics": "background/leaf logits",
            },
            "minimum_component_area_px": self.minimum_component_area_px,
            "max_detections": self.max_detections,
        }

    def predict_probability(self, image_path: str) -> np.ndarray:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for semantic leaf inference") from error
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read image for semantic leaf inference: {image_path}")
        image_height, image_width = image.shape[:2]
        resized = cv2.resize(
            image, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = rgb.transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        logits = np.asarray(
            self.runtime.run([self.output_name], {self.input_name: tensor})[0]
        )
        expected = (1, 2, self.input_height, self.input_width)
        if logits.shape != expected or not np.issubdtype(logits.dtype, np.floating):
            raise ValueError(
                f"semantic leaf runtime returned {logits.dtype} {logits.shape}, expected floating {expected}"
            )
        if not np.all(np.isfinite(logits)):
            raise ValueError("semantic leaf runtime returned non-finite logits")
        probability = _stable_softmax(logits.astype(np.float32), axis=1)[0, 1]
        original_probability = cv2.resize(
            probability, (image_width, image_height), interpolation=cv2.INTER_LINEAR
        )
        return original_probability

    def detections_from_probability(self, probability: np.ndarray) -> list[Detection]:
        return _leaf_probability_to_detections(
            probability,
            confidence=self.confidence,
            minimum_component_area_px=self.minimum_component_area_px,
        )[: self.max_detections]

    def predict(self, image_path: str) -> list[Detection]:
        return self.detections_from_probability(self.predict_probability(image_path))


class S100PHbmDetector:
    """RDK S100/S100P HBM adapter using the official two-plane NV12 API.

    `hbm_runtime` is imported only on the board.  Tests may inject a compatible
    runtime object, so preprocessing, tensor ordering and fail-closed output
    validation remain verifiable on a development host.
    """

    def __init__(
        self,
        model_path: str,
        *,
        class_names: tuple[str, ...],
        confidence: float,
        iou: float = 0.55,
        segmentation: bool = False,
        mask_threshold: float = 0.50,
        max_detections: int = 300,
        runtime=None,
        source_crop_fraction: tuple[float, float, float, float] | None = None,
        letterbox_pad_value: int = 127,
        included_class_ids: tuple[int, ...] | None = None,
    ):
        model = Path(model_path)
        if runtime is None:
            if not model.is_file():
                raise FileNotFoundError(model)
            try:
                from hbm_runtime import HB_HBMRuntime
            except ImportError as error:
                raise RuntimeError(
                    "S100P HBM inference requires the board hbm-runtime package"
                ) from error
            runtime = HB_HBMRuntime(str(model))
        self.runtime = runtime
        self.class_names = tuple(normalize_label(name) for name in class_names)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.segmentation = bool(segmentation)
        self.mask_threshold = float(mask_threshold)
        self.max_detections = int(max_detections)
        self.letterbox_pad_value = int(letterbox_pad_value)
        self.included_class_ids = (
            tuple(int(value) for value in included_class_ids)
            if included_class_ids is not None else None
        )
        if isinstance(letterbox_pad_value, bool) or not 0 <= self.letterbox_pad_value <= 255:
            raise ValueError("letterbox_pad_value must be an integer in [0, 255]")
        if source_crop_fraction is not None:
            fractional_crop(np.zeros((2, 2), dtype=np.uint8), source_crop_fraction)
        self.source_crop_fraction = source_crop_fraction
        if not self.class_names:
            raise ValueError("HBM detector requires at least one class name")
        if self.included_class_ids is not None and (
            not self.included_class_ids
            or len(set(self.included_class_ids)) != len(self.included_class_ids)
            or min(self.included_class_ids) < 0
            or max(self.included_class_ids) >= len(self.class_names)
        ):
            raise ValueError("included_class_ids must be unique in-range class indices")
        if self.max_detections <= 0:
            raise ValueError("HBM max_detections must be positive")
        model_names = list(getattr(runtime, "model_names", []))
        if len(model_names) != 1:
            raise ValueError("HBM file must expose exactly one model")
        self.model_name = model_names[0]
        self.input_names = list(runtime.input_names[self.model_name])
        if len(self.input_names) != 2:
            raise ValueError("S100P HBM model must expose Y and UV input planes")
        shapes = runtime.input_shapes[self.model_name]
        y_shape = tuple(int(value) for value in shapes[self.input_names[0]])
        uv_shape = tuple(int(value) for value in shapes[self.input_names[1]])
        if len(y_shape) != 4 or y_shape[0] != 1 or y_shape[3] != 1:
            raise ValueError(f"invalid HBM Y-plane input shape: {y_shape}")
        self.input_height, self.input_width = y_shape[1], y_shape[2]
        expected_uv = (1, self.input_height // 2, self.input_width // 2, 2)
        if uv_shape != expected_uv:
            raise ValueError(f"invalid HBM UV-plane input shape: {uv_shape}, expected {expected_uv}")
        if self.input_width % 2 or self.input_height % 2:
            raise ValueError("NV12 HBM input dimensions must be even")
        self.output_names = list(runtime.output_names[self.model_name])
        expected_outputs = 10 if self.segmentation else 6
        if len(self.output_names) != expected_outputs:
            raise ValueError(
                f"HBM {'segmentation' if self.segmentation else 'detection'} model must expose "
                f"{expected_outputs} outputs, got {len(self.output_names)}"
            )
        output_shapes_by_model = getattr(runtime, "output_shapes", None)
        if not isinstance(output_shapes_by_model, dict):
            raise ValueError("HBM runtime does not expose output_shapes metadata")
        output_shapes = output_shapes_by_model.get(self.model_name)
        if not isinstance(output_shapes, dict) or set(output_shapes) != set(self.output_names):
            raise ValueError("HBM output_shapes metadata does not match declared outputs")
        self.output_shapes = {
            name: tuple(int(value) for value in output_shapes[name])
            for name in self.output_names
        }
        self.expected_decode_shapes = self._expected_decode_shapes()
        self.decode_output_names = self._match_decode_output_names(
            self.output_shapes, self.expected_decode_shapes
        )
        output_dtypes_by_model = getattr(runtime, "output_dtypes", {})
        output_dtypes = (
            output_dtypes_by_model.get(self.model_name, {})
            if isinstance(output_dtypes_by_model, dict)
            else {}
        )
        self.output_dtypes = {
            name: str(output_dtypes.get(name, "unknown")) for name in self.output_names
        }
        input_dtypes_by_model = getattr(runtime, "input_dtypes", {})
        input_dtypes = (
            input_dtypes_by_model.get(self.model_name, {})
            if isinstance(input_dtypes_by_model, dict)
            else {}
        )
        self.input_dtypes = {
            name: str(input_dtypes.get(name, "unknown")) for name in self.input_names
        }

    def _expected_decode_shapes(self) -> list[tuple[int, int, int, int]]:
        shapes: list[tuple[int, int, int, int]] = []
        for stride in (8, 16, 32):
            height, width = self.input_height // stride, self.input_width // stride
            shapes.extend(
                [
                    (1, height, width, len(self.class_names)),
                    (1, height, width, 64),
                ]
            )
            if self.segmentation:
                shapes.append((1, height, width, 32))
        if self.segmentation:
            shapes.append((1, self.input_height // 4, self.input_width // 4, 32))
        return shapes

    @staticmethod
    def _match_decode_output_names(
        output_shapes: dict[str, tuple[int, ...]],
        expected_shapes: list[tuple[int, int, int, int]],
    ) -> list[str]:
        remaining = set(output_shapes)
        ordered: list[str] = []
        for expected in expected_shapes:
            candidates = sorted(
                name for name in remaining if output_shapes[name] == expected
            )
            if len(candidates) != 1:
                raise ValueError(
                    f"HBM outputs cannot be uniquely matched to expected shape {expected}; "
                    f"candidates={candidates}"
                )
            selected = candidates[0]
            ordered.append(selected)
            remaining.remove(selected)
        if remaining:
            raise ValueError(f"HBM exposes unmatched output tensors: {sorted(remaining)}")
        return ordered

    def runtime_contract(self) -> dict:
        return {
            "schema": "sanitation-s100p-hbm-runtime-contract/1",
            "model_name": self.model_name,
            "task": "segmentation" if self.segmentation else "detection",
            "class_names": list(self.class_names),
            "included_class_ids": (
                list(self.included_class_ids)
                if self.included_class_ids is not None else None
            ),
            "input_size_wh": [self.input_width, self.input_height],
            "letterbox_pad_value_bgr": [self.letterbox_pad_value] * 3,
            "source_crop_fraction_xyxy": (
                list(self.source_crop_fraction)
                if self.source_crop_fraction is not None
                else None
            ),
            "inputs": [
                {
                    "name": name,
                    "shape": list(
                        int(value)
                        for value in self.runtime.input_shapes[self.model_name][name]
                    ),
                    "dtype": self.input_dtypes[name],
                }
                for name in self.input_names
            ],
            "outputs_declared": [
                {
                    "name": name,
                    "shape": list(self.output_shapes[name]),
                    "dtype": self.output_dtypes[name],
                }
                for name in self.output_names
            ],
            "decode_output_order": list(self.decode_output_names),
        }

    def _preprocess(self, image_path: str) -> tuple[list[np.ndarray], int, int, int, int]:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for S100P NV12 preprocessing") from error
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read image for S100P inference: {image_path}")
        image, offset_x, offset_y = fractional_crop(image, self.source_crop_fraction)
        image_height, image_width = image.shape[:2]
        scale, shift_x, shift_y = letterbox_parameters(
            image_width,
            image_height,
            self.input_width,
            self.input_height,
        )
        resized_width = int(image_width * scale)
        resized_height = int(image_height * scale)
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        right = self.input_width - resized_width - shift_x
        bottom = self.input_height - resized_height - shift_y
        letterboxed = cv2.copyMakeBorder(
            resized,
            shift_y,
            bottom,
            shift_x,
            right,
            cv2.BORDER_CONSTANT,
            value=(self.letterbox_pad_value,) * 3,
        )
        area = self.input_height * self.input_width
        planar = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2YUV_I420).reshape(area * 3 // 2)
        y = planar[:area].reshape(1, self.input_height, self.input_width, 1)
        u = planar[area : area + area // 4].reshape(
            self.input_height // 2, self.input_width // 2
        )
        v = planar[area + area // 4 :].reshape(
            self.input_height // 2, self.input_width // 2
        )
        uv = np.stack((u, v), axis=-1)[None, ...]
        return (
            [np.ascontiguousarray(y), np.ascontiguousarray(uv)],
            image_width,
            image_height,
            offset_x,
            offset_y,
        )

    def predict_with_timing(
        self, image_path: str
    ) -> tuple[list[Detection], dict[str, float]]:
        """Run one HBM image and expose host/BPU/postprocess timing separately.

        The runtime call is the only section labelled ``inference``.  This
        avoids folding image decode/NV12 conversion or Python decoding into a
        claimed BPU latency when Phase B measurements are collected on-board.
        """
        started_ns = time.perf_counter_ns()
        inputs, image_width, image_height, offset_x, offset_y = self._preprocess(image_path)
        preprocessed_ns = time.perf_counter_ns()
        raw = self.runtime.run(dict(zip(self.input_names, inputs)))
        inferred_ns = time.perf_counter_ns()
        if self.model_name not in raw or not isinstance(raw[self.model_name], dict):
            raise ValueError("HBM runtime returned an unexpected model-output mapping")
        model_outputs = raw[self.model_name]
        if any(name not in model_outputs for name in self.output_names):
            raise ValueError("HBM runtime omitted one or more declared output tensors")
        outputs = [np.asarray(model_outputs[name]) for name in self.decode_output_names]
        actual_shapes = [tuple(int(value) for value in output.shape) for output in outputs]
        if actual_shapes != self.expected_decode_shapes:
            raise ValueError(
                f"HBM runtime output shapes changed after model load: {actual_shapes}, "
                f"expected {self.expected_decode_shapes}"
            )
        if any(np.issubdtype(output.dtype, np.integer) for output in outputs):
            raise ValueError(
                "HBM runtime returned integer outputs; dequantize every tensor with its "
                "compiler scale/zero-point before sanitation decoding"
            )
        common = {
            "image_width": image_width,
            "image_height": image_height,
            "class_names": self.class_names,
            "confidence": self.confidence,
            "nms_iou": self.iou,
            "input_width": self.input_width,
            "input_height": self.input_height,
            "included_class_ids": self.included_class_ids,
            "max_detections": self.max_detections,
        }
        if self.segmentation:
            detections = decode_drobotics_yolo11_segment(
                outputs,
                mask_threshold=self.mask_threshold,
                **common,
            )
        else:
            detections = decode_drobotics_yolo11(outputs, **common)
        translated = [
            translate_detection(detection, offset_x, offset_y)
            for detection in detections
        ]
        result = sorted(translated, key=lambda detection: detection.score, reverse=True)[
            : self.max_detections
        ]
        completed_ns = time.perf_counter_ns()
        return result, {
            "preprocess": (preprocessed_ns - started_ns) / 1_000_000.0,
            "inference": (inferred_ns - preprocessed_ns) / 1_000_000.0,
            "postprocess": (completed_ns - inferred_ns) / 1_000_000.0,
            "total": (completed_ns - started_ns) / 1_000_000.0,
        }

    def predict(self, image_path: str) -> list[Detection]:
        detections, _timing = self.predict_with_timing(image_path)
        return detections


class S100PHbmLeafCoverageDetector:
    """S100/S100P HBM adapter for a one-output semantic leaf graph."""

    def __init__(
        self,
        model_path: str,
        *,
        confidence: float = 0.30,
        minimum_component_area_px: int = 64,
        max_detections: int = 500,
        runtime=None,
    ):
        if not 0.0 < confidence < 1.0:
            raise ValueError("semantic leaf confidence must be between zero and one")
        if minimum_component_area_px < 1 or max_detections < 1:
            raise ValueError("semantic leaf component/max detection limits must be positive")
        model = Path(model_path)
        if runtime is None:
            if not model.is_file():
                raise FileNotFoundError(model)
            try:
                from hbm_runtime import HB_HBMRuntime
            except ImportError as error:
                raise RuntimeError(
                    "S100P HBM inference requires the board hbm-runtime package"
                ) from error
            runtime = HB_HBMRuntime(str(model))
        self.runtime = runtime
        model_names = list(getattr(runtime, "model_names", []))
        if len(model_names) != 1:
            raise ValueError("semantic leaf HBM must expose exactly one model")
        self.model_name = model_names[0]
        self.input_names = list(runtime.input_names[self.model_name])
        if len(self.input_names) != 2:
            raise ValueError("semantic leaf HBM must expose Y and UV input planes")
        input_shapes = runtime.input_shapes[self.model_name]
        y_shape = tuple(int(value) for value in input_shapes[self.input_names[0]])
        uv_shape = tuple(int(value) for value in input_shapes[self.input_names[1]])
        if len(y_shape) != 4 or y_shape[0] != 1 or y_shape[3] != 1:
            raise ValueError(f"invalid semantic leaf Y-plane shape: {y_shape}")
        self.input_height, self.input_width = y_shape[1], y_shape[2]
        if uv_shape != (1, self.input_height // 2, self.input_width // 2, 2):
            raise ValueError(f"invalid semantic leaf UV-plane shape: {uv_shape}")
        if self.input_width % 2 or self.input_height % 2:
            raise ValueError("semantic leaf NV12 dimensions must be even")
        self.output_names = list(runtime.output_names[self.model_name])
        if len(self.output_names) != 1:
            raise ValueError("semantic leaf HBM must expose exactly one output")
        output_shapes_by_model = getattr(runtime, "output_shapes", None)
        if not isinstance(output_shapes_by_model, dict):
            raise ValueError("semantic leaf HBM lacks output_shapes metadata")
        output_shapes = output_shapes_by_model.get(self.model_name)
        if not isinstance(output_shapes, dict) or set(output_shapes) != set(self.output_names):
            raise ValueError("semantic leaf output_shapes do not match declared outputs")
        self.output_name = self.output_names[0]
        self.output_shape = tuple(int(value) for value in output_shapes[self.output_name])
        nchw = (1, 2, self.input_height, self.input_width)
        nhwc = (1, self.input_height, self.input_width, 2)
        if self.output_shape == nchw:
            self.output_layout = "NCHW"
        elif self.output_shape == nhwc:
            self.output_layout = "NHWC"
        else:
            raise ValueError(
                f"semantic leaf output is {self.output_shape}, expected {nchw} or {nhwc}"
            )
        input_dtypes = getattr(runtime, "input_dtypes", {}).get(self.model_name, {})
        output_dtypes = getattr(runtime, "output_dtypes", {}).get(self.model_name, {})
        self.input_dtypes = {
            name: str(input_dtypes.get(name, "unknown")) for name in self.input_names
        }
        self.output_dtype = str(output_dtypes.get(self.output_name, "unknown"))
        self.confidence = float(confidence)
        self.minimum_component_area_px = int(minimum_component_area_px)
        self.max_detections = int(max_detections)

    def runtime_contract(self) -> dict:
        return {
            "schema": "sanitation-s100p-hbm-runtime-contract/1",
            "model_name": self.model_name,
            "task": "leaf_coverage_semantic_segmentation",
            "class_names": ["leaf"],
            "input_size_wh": [self.input_width, self.input_height],
            "input_resize": "direct_bilinear",
            "inputs": [
                {
                    "name": name,
                    "shape": [
                        int(value)
                        for value in self.runtime.input_shapes[self.model_name][name]
                    ],
                    "dtype": self.input_dtypes[name],
                }
                for name in self.input_names
            ],
            "outputs_declared": [
                {
                    "name": self.output_name,
                    "shape": list(self.output_shape),
                    "dtype": self.output_dtype,
                    "layout": self.output_layout,
                }
            ],
            "decode_output_order": [self.output_name],
            "minimum_component_area_px": self.minimum_component_area_px,
            "max_detections": self.max_detections,
        }

    def _preprocess(self, image_path: str) -> tuple[list[np.ndarray], int, int]:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for S100P NV12 preprocessing") from error
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read image for semantic leaf HBM inference: {image_path}")
        image_height, image_width = image.shape[:2]
        resized = cv2.resize(
            image, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        area = self.input_height * self.input_width
        planar = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV_I420).reshape(area * 3 // 2)
        y = planar[:area].reshape(1, self.input_height, self.input_width, 1)
        u = planar[area : area + area // 4].reshape(
            self.input_height // 2, self.input_width // 2
        )
        v = planar[area + area // 4 :].reshape(
            self.input_height // 2, self.input_width // 2
        )
        uv = np.stack((u, v), axis=-1)[None]
        return [np.ascontiguousarray(y), np.ascontiguousarray(uv)], image_width, image_height

    def predict_probability(self, image_path: str) -> np.ndarray:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for semantic leaf HBM inference") from error
        inputs, image_width, image_height = self._preprocess(image_path)
        raw = self.runtime.run(dict(zip(self.input_names, inputs)))
        if self.model_name not in raw or not isinstance(raw[self.model_name], dict):
            raise ValueError("semantic leaf HBM returned an unexpected model-output mapping")
        model_outputs = raw[self.model_name]
        if set(model_outputs) != {self.output_name}:
            raise ValueError("semantic leaf HBM output set changed after model load")
        logits = np.asarray(model_outputs[self.output_name])
        if tuple(logits.shape) != self.output_shape:
            raise ValueError("semantic leaf HBM output shape changed after model load")
        if not np.issubdtype(logits.dtype, np.floating):
            raise ValueError("semantic leaf HBM returned integer logits without dequantization")
        if not np.all(np.isfinite(logits)):
            raise ValueError("semantic leaf HBM returned non-finite logits")
        if self.output_layout == "NHWC":
            logits = logits.transpose(0, 3, 1, 2)
        probability = _stable_softmax(logits.astype(np.float32), axis=1)[0, 1]
        original_probability = cv2.resize(
            probability, (image_width, image_height), interpolation=cv2.INTER_LINEAR
        )
        return original_probability

    def detections_from_probability(self, probability: np.ndarray) -> list[Detection]:
        return _leaf_probability_to_detections(
            probability,
            confidence=self.confidence,
            minimum_component_area_px=self.minimum_component_area_px,
        )[: self.max_detections]

    def predict(self, image_path: str) -> list[Detection]:
        return self.detections_from_probability(self.predict_probability(image_path))
