from __future__ import annotations

import numpy as np
import pytest

from sanitation_vision.detectors import decode_drobotics_yolo11_segment


def synthetic_outputs() -> list[np.ndarray]:
    outputs: list[np.ndarray] = []
    for size in (80, 40, 20):
        classes = np.full((1, size, size, 1), -20.0, dtype=np.float32)
        boxes = np.full((1, size, size, 64), -20.0, dtype=np.float32)
        coefficients = np.zeros((1, size, size, 32), dtype=np.float32)
        boxes[..., 4] = 20.0
        boxes[..., 16 + 4] = 20.0
        boxes[..., 32 + 4] = 20.0
        boxes[..., 48 + 4] = 20.0
        outputs.extend((classes, boxes, coefficients))
    outputs[0][0, 20, 20, 0] = 8.0
    outputs[2][0, 20, 20, 0] = 2.0
    proto = np.full((1, 160, 160, 32), -2.0, dtype=np.float32)
    proto[0, 32:50, 32:50, 0] = 2.0
    outputs.append(proto)
    return outputs


def test_segment_decoder_returns_leaf_polygon() -> None:
    detections = decode_drobotics_yolo11_segment(
        synthetic_outputs(), image_width=640, image_height=640, confidence=0.1
    )

    assert len(detections) == 1
    assert detections[0].label == "leaf"
    assert detections[0].score > 0.99
    assert len(detections[0].polygon) >= 3
    assert detections[0].bbox_xyxy == pytest.approx((132.0, 132.0, 196.0, 196.0), abs=0.1)
    x1, y1, x2, y2 = detections[0].bbox_xyxy
    assert all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in detections[0].polygon)


def test_segment_decoder_rejects_wrong_output_count() -> None:
    with pytest.raises(ValueError, match="expected 10"):
        decode_drobotics_yolo11_segment([], image_width=640, image_height=640)
