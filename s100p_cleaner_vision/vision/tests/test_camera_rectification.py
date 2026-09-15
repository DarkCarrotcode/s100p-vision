import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2  # noqa: F401
except ImportError:
    cv2 = None

from cleaner_vision.camera_rectification import FrameRectifier, RectificationCalibration


def _payload(lens_model: str = "brown_conrady") -> dict:
    return {
        "protocol": "cleaner.camera-rectification/1.0",
        "camera_id": "synthetic_camera",
        "lens_model": lens_model,
        "source_image_size": [64, 48],
        "rectified_image_size": [64, 48],
        "camera_matrix": [[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0],
        "rectified_camera_matrix": [[50.0, 0.0, 31.5], [0.0, 50.0, 23.5], [0.0, 0.0, 1.0]],
        "rectification_rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "calibration": {
            "source": "synthetic checkerboard test only",
            "dataset_sha256": "a" * 64,
            "calibration_images": 20,
            "independent_validation_views": 6,
            "training_rms_px": 0.25,
            "validation_mean_px": 0.30,
            "validation_p95_px": 0.60,
            "validation_max_px": 0.90,
            "image_coverage_x": 0.85,
            "image_coverage_y": 0.80
        },
        "qualification": {"passed": True, "reviewer": "unit-test"}
    }


class CameraRectificationTests(unittest.TestCase):
    def _load(self, payload: dict, *, require_qualified: bool = True) -> RectificationCalibration:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "rectification.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return RectificationCalibration.from_file(path, require_qualified=require_qualified)

    @unittest.skipIf(cv2 is None, "OpenCV runtime is not installed in this Python environment")
    def test_brown_and_fisheye_zero_distortion_rectify_exact_size(self) -> None:
        frame = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
        for lens_model in ("brown_conrady", "opencv_fisheye"):
            with self.subTest(lens_model=lens_model):
                calibration = self._load(_payload(lens_model))
                rectifier = FrameRectifier(calibration)
                output = rectifier.rectify(frame)
                self.assertEqual(output.shape, frame.shape)
                if lens_model == "brown_conrady":
                    self.assertLessEqual(
                        int(np.abs(output[2:-2].astype(np.int16) - frame[2:-2].astype(np.int16)).max()),
                        1,
                    )
                else:
                    # A zero-coefficient fisheye model is still a fisheye projection,
                    # not a pinhole identity transform.  Verify deterministic mapping.
                    self.assertTrue(np.array_equal(output, rectifier.rectify(frame)))
                    self.assertGreater(int(np.count_nonzero(output)), 0)

    @unittest.skipIf(cv2 is None, "OpenCV runtime is not installed in this Python environment")
    def test_resolution_mismatch_fails_closed(self) -> None:
        rectifier = FrameRectifier(self._load(_payload()))
        with self.assertRaisesRegex(ValueError, "resolution"):
            rectifier.rectify(np.zeros((24, 32, 3), dtype=np.uint8))

    def test_unqualified_or_weak_evidence_is_rejected(self) -> None:
        payload = _payload()
        payload["qualification"]["passed"] = False
        payload["qualification"]["reviewer"] = ""
        with self.assertRaisesRegex(ValueError, "not qualified"):
            self._load(payload)
        payload = _payload()
        payload["calibration"]["validation_p95_px"] = 2.0
        payload["calibration"]["validation_max_px"] = 2.5
        with self.assertRaisesRegex(ValueError, "P95"):
            self._load(payload)
        payload = _payload()
        payload["calibration"]["image_coverage_x"] = 0.4
        with self.assertRaisesRegex(ValueError, "coverage"):
            self._load(payload)

    def test_lens_model_controls_coefficient_count_and_unknown_fields_fail(self) -> None:
        payload = _payload("opencv_fisheye")
        payload["distortion_coefficients"].append(0.0)
        with self.assertRaisesRegex(ValueError, "coefficient count"):
            self._load(payload)
        payload = copy.deepcopy(_payload())
        payload["guessed_fov_deg"] = 190
        with self.assertRaisesRegex(ValueError, "incomplete or unknown"):
            self._load(payload)

    def test_manual_construction_cannot_bypass_intrinsic_checks(self) -> None:
        calibration = self._load(_payload())
        object.__setattr__(calibration, "camera_matrix", np.zeros((3, 3), dtype=np.float64))
        with self.assertRaisesRegex(ValueError, "focal lengths"):
            calibration.validate()


if __name__ == "__main__":
    unittest.main()
