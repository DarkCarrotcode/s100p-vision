from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.backends.s100p_hbm_backend import S100PHbmBackend


@dataclass(frozen=True)
class _Detection:
    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...] = ()


class _FakeDetector:
    input_width = 640
    input_height = 640

    def __init__(self, detections=None, timing=None) -> None:
        self.detections = detections or []
        self.timing = timing or {
            "preprocess": 1.0,
            "inference": 2.0,
            "postprocess": 3.0,
            "total": 6.0,
        }

    def predict_with_timing(self, _image_path: str):
        return self.detections, self.timing


class S100PHbmBackendTests(unittest.TestCase):
    def test_converts_verified_hbm_detection_to_pipeline_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "candidate.hbm"
            model.write_bytes(b"test-hbm")
            backend = S100PHbmBackend(
                model,
                class_names=("litter", "static_obstacle"),
                confidence=0.2,
                detector=_FakeDetector([
                    _Detection(
                        "static_obstacle", 0.8, (10.0, 20.0, 30.0, 50.0),
                        ((10.0, 20.0), (30.0, 20.0), (28.0, 50.0), (12.0, 48.0)),
                    )
                ]),
            )
            candidates, timing = backend.predict("frame.jpg")

        self.assertEqual(candidates[0].class_id, 1)
        self.assertEqual(candidates[0].class_name, "static_obstacle")
        self.assertEqual(len(candidates[0].polygon_xy_px), 4)
        self.assertEqual(timing["inference"], 2.0)
        self.assertEqual(timing["total"], 6.0)
        self.assertEqual(backend.model_info.runtime, "drobotics-hbm-runtime")
        self.assertNotEqual(backend.model_info.sha256, "0" * 64)

    def test_unknown_runtime_class_fails_closed(self) -> None:
        backend = S100PHbmBackend(
            "injected.hbm",
            class_names=("litter",),
            confidence=0.2,
            detector=_FakeDetector([_Detection("person", 0.9, (1.0, 1.0, 2.0, 2.0))]),
        )
        with self.assertRaisesRegex(ValueError, "undeclared class"):
            backend.predict("frame.jpg")

    def test_included_class_names_must_be_a_nonempty_subset(self) -> None:
        with self.assertRaisesRegex(ValueError, "included_class_names"):
            S100PHbmBackend(
                "injected.hbm", class_names=("static_obstacle",), confidence=0.2,
                included_class_names=("person",), detector=_FakeDetector(),
            )

    def test_integer_mask_contour_is_clamped_to_subpixel_bbox(self) -> None:
        backend = S100PHbmBackend(
            "injected.hbm",
            class_names=("static_obstacle",),
            confidence=0.06,
            detector=_FakeDetector([
                _Detection(
                    "static_obstacle",
                    0.8,
                    (336.397, 714.760, 383.897, 799.481),
                    ((336.0, 714.0), (383.0, 714.0), (383.0, 799.0)),
                )
            ]),
        )
        candidates, _timing = backend.predict("frame.jpg")
        polygon = candidates[0].polygon_xy_px
        self.assertEqual(polygon[0], (336.397, 714.760))
        self.assertTrue(all(336.397 <= x <= 383.897 for x, _y in polygon))
        self.assertTrue(all(714.760 <= y <= 799.481 for _x, y in polygon))

    def test_non_path_input_and_incomplete_timing_are_rejected(self) -> None:
        backend = S100PHbmBackend(
            "injected.hbm",
            class_names=("litter",),
            confidence=0.2,
            detector=_FakeDetector(timing={"inference": 1.0}),
        )
        with self.assertRaises(TypeError):
            backend.predict(object())
        with self.assertRaisesRegex(ValueError, "incomplete timing"):
            backend.predict("frame.jpg")

    def test_missing_total_is_derived_but_inconsistent_total_is_rejected(self) -> None:
        derived = S100PHbmBackend(
            "injected.hbm",
            class_names=("litter",),
            confidence=0.2,
            detector=_FakeDetector(timing={
                "preprocess": 1.0, "inference": 2.0, "postprocess": 3.0,
            }),
        )
        _, timing = derived.predict("frame.jpg")
        self.assertEqual(timing["total"], 6.0)

        inconsistent = S100PHbmBackend(
            "injected.hbm",
            class_names=("litter",),
            confidence=0.2,
            detector=_FakeDetector(timing={
                "preprocess": 1.0,
                "inference": 2.0,
                "postprocess": 3.0,
                "total": 5.0,
            }),
        )
        with self.assertRaisesRegex(ValueError, "smaller than its stages"):
            inconsistent.predict("frame.jpg")


if __name__ == "__main__":
    unittest.main()
