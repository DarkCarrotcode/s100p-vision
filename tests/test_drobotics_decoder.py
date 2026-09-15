from __future__ import annotations

import unittest

import numpy as np

from sanitation_vision.detectors import decode_drobotics_yolo11, letterbox_parameters


class DRoboticsDecoderTests(unittest.TestCase):
    def test_letterbox_matches_rdk_integer_padding(self) -> None:
        scale, shift_x, shift_y = letterbox_parameters(1280, 720)
        self.assertEqual(scale, 0.5)
        self.assertEqual(shift_x, 0)
        self.assertEqual(shift_y, 140)

    def test_decodes_one_dfl_detection(self) -> None:
        outputs = []
        for size in (80, 40, 20):
            outputs.append(np.full((1, size, size, 1), -20.0, dtype=np.float32))
            outputs.append(np.full((1, size, size, 64), -20.0, dtype=np.float32))
        outputs[0][0, 10, 12, 0] = 10.0
        # Peak all four DFL distributions at bin 2.
        for side in range(4):
            outputs[1][0, 10, 12, side * 16 + 2] = 20.0
        detections = decode_drobotics_yolo11(
            outputs,
            image_width=640,
            image_height=640,
            confidence=0.11,
        )
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.label, "litter")
        self.assertGreater(detection.score, 0.99)
        self.assertTrue(np.allclose(detection.bbox_xyxy, (84.0, 68.0, 116.0, 100.0), atol=0.01))

    def test_rejects_wrong_head_layout(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 6 outputs"):
            decode_drobotics_yolo11([], image_width=640, image_height=640)


if __name__ == "__main__":
    unittest.main()
