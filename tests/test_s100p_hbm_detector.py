from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from sanitation_vision.detectors import S100PHbmDetector, S100PHbmLeafCoverageDetector


class FakeHbmRuntime:
    def __init__(self, *, integer_outputs: bool = False, shuffled_outputs: bool = False):
        self.model_names = ["sanitation"]
        self.input_names = {"sanitation": ["images_y", "images_uv"]}
        self.input_shapes = {
            "sanitation": {
                "images_y": [1, 64, 64, 1],
                "images_uv": [1, 32, 32, 2],
            }
        }
        names = ["cls8", "box8", "cls16", "box16", "cls32", "box32"]
        if shuffled_outputs:
            names = ["box32", "cls8", "box16", "cls32", "box8", "cls16"]
        self.output_names = {"sanitation": names}
        dtype = np.int8 if integer_outputs else np.float32
        self.outputs = {}
        for stride in (8, 16, 32):
            height = width = 64 // stride
            self.outputs[f"cls{stride}"] = np.full(
                (1, height, width, 1), -20, dtype=dtype
            )
            self.outputs[f"box{stride}"] = np.zeros(
                (1, height, width, 64), dtype=dtype
            )
        self.output_shapes = {
            "sanitation": {name: list(self.outputs[name].shape) for name in names}
        }
        self.output_dtypes = {
            "sanitation": {name: str(self.outputs[name].dtype) for name in names}
        }
        self.input_dtypes = {
            "sanitation": {"images_y": "uint8", "images_uv": "uint8"}
        }
        self.last_feed = None

    def run(self, feed: dict[str, np.ndarray]) -> dict:
        self.last_feed = feed
        return {"sanitation": self.outputs}


class FakeSegHbmRuntime(FakeHbmRuntime):
    def __init__(self):
        super().__init__()
        for stride in (8, 16, 32):
            height = width = 64 // stride
            self.outputs[f"coef{stride}"] = np.zeros(
                (1, height, width, 32), dtype=np.float32
            )
        self.outputs["proto"] = np.zeros((1, 16, 16, 32), dtype=np.float32)
        names = [
            "proto", "box32", "coef8", "cls16", "box8",
            "coef32", "cls8", "coef16", "box16", "cls32",
        ]
        self.output_names = {"sanitation": names}
        self.output_shapes = {
            "sanitation": {name: list(self.outputs[name].shape) for name in names}
        }
        self.output_dtypes = {
            "sanitation": {name: str(self.outputs[name].dtype) for name in names}
        }


class FakeSemanticLeafHbmRuntime:
    def __init__(self, *, layout="NCHW", integer=False):
        self.model_names = ["leaf_semantic"]
        self.input_names = {"leaf_semantic": ["images_y", "images_uv"]}
        self.input_shapes = {
            "leaf_semantic": {
                "images_y": [1, 32, 64, 1],
                "images_uv": [1, 16, 32, 2],
            }
        }
        self.output_names = {"leaf_semantic": ["leaf_logits"]}
        dtype = np.int8 if integer else np.float32
        logits = np.zeros((1, 2, 32, 64), dtype=dtype)
        logits[:, 1] = -10
        logits[:, 1, 8:24, 16:48] = 10
        if layout == "NHWC":
            logits = logits.transpose(0, 2, 3, 1)
        self.outputs = {"leaf_logits": logits}
        self.output_shapes = {
            "leaf_semantic": {"leaf_logits": list(logits.shape)}
        }
        self.output_dtypes = {
            "leaf_semantic": {"leaf_logits": str(logits.dtype)}
        }
        self.input_dtypes = {
            "leaf_semantic": {"images_y": "uint8", "images_uv": "uint8"}
        }
        self.last_feed = None

    def run(self, feed):
        self.last_feed = feed
        return {"leaf_semantic": self.outputs}


def test_hbm_detector_prepares_two_plane_nv12_and_decodes_outputs(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (80, 40), (20, 100, 180)).save(image)
    runtime = FakeHbmRuntime()
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        runtime=runtime,
    )
    assert detector.predict(str(image)) == []
    assert runtime.last_feed is not None
    assert runtime.last_feed["images_y"].shape == (1, 64, 64, 1)
    assert runtime.last_feed["images_uv"].shape == (1, 32, 32, 2)
    assert runtime.last_feed["images_y"].dtype == np.uint8
    assert runtime.last_feed["images_uv"].dtype == np.uint8
    assert runtime.last_feed["images_y"].flags.c_contiguous
    assert runtime.last_feed["images_uv"].flags.c_contiguous


def test_hbm_detector_binds_letterbox_pad_value_to_runtime_contract(
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (80, 40), (20, 100, 180)).save(image)
    runtime = FakeHbmRuntime()
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        letterbox_pad_value=114,
        runtime=runtime,
    )
    detector.predict(str(image))
    assert detector.runtime_contract()["letterbox_pad_value_bgr"] == [114, 114, 114]
    with pytest.raises(ValueError, match="letterbox_pad_value"):
        S100PHbmDetector(
            "unused.hbm",
            class_names=("litter",),
            confidence=0.11,
            letterbox_pad_value=256,
            runtime=FakeHbmRuntime(),
        )


def test_hbm_detector_reports_preprocess_runtime_and_postprocess_separately(
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (80, 40), (20, 100, 180)).save(image)
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        runtime=FakeHbmRuntime(),
    )
    detections, timing = detector.predict_with_timing(str(image))
    assert detections == []
    assert set(timing) == {"preprocess", "inference", "postprocess", "total"}
    assert all(value >= 0.0 for value in timing.values())
    assert timing["total"] == pytest.approx(
        timing["preprocess"] + timing["inference"] + timing["postprocess"]
    )


def test_hbm_detector_crops_source_and_records_coordinate_offset(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (80, 40), (20, 100, 180)).save(image)
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("road_hazard",),
        confidence=0.11,
        source_crop_fraction=(0.0, 0.25, 1.0, 1.0),
        runtime=FakeHbmRuntime(),
    )
    inputs, width, height, offset_x, offset_y = detector._preprocess(str(image))
    assert (width, height) == (80, 30)
    assert (offset_x, offset_y) == (0, 10)
    assert inputs[0].shape == (1, 64, 64, 1)
    assert detector.runtime_contract()["source_crop_fraction_xyxy"] == [
        0.0, 0.25, 1.0, 1.0
    ]


def test_hbm_detector_rejects_raw_integer_outputs_without_quantization_metadata(
    tmp_path: Path,
) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "gray").save(image)
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        runtime=FakeHbmRuntime(integer_outputs=True),
    )
    with pytest.raises(ValueError, match="dequantize every tensor"):
        detector.predict(str(image))


def test_hbm_detector_maps_shuffled_runtime_outputs_by_shape(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "gray").save(image)
    runtime = FakeHbmRuntime(shuffled_outputs=True)
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        runtime=runtime,
    )
    assert detector.decode_output_names == [
        "cls8", "box8", "cls16", "box16", "cls32", "box32"
    ]
    assert detector.predict(str(image)) == []
    contract = detector.runtime_contract()
    assert contract["outputs_declared"][0]["name"] == "box32"
    assert contract["decode_output_order"][0] == "cls8"


def test_hbm_detector_rejects_output_shape_contract_without_unique_mapping() -> None:
    runtime = FakeHbmRuntime()
    runtime.output_shapes["sanitation"]["cls16"] = [1, 8, 8, 1]
    with pytest.raises(ValueError, match="cannot be uniquely matched"):
        S100PHbmDetector(
            "unused.hbm",
            class_names=("litter",),
            confidence=0.11,
            runtime=runtime,
        )


def test_hbm_detector_rejects_runtime_shape_change_after_load(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "gray").save(image)
    runtime = FakeHbmRuntime()
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("litter",),
        confidence=0.11,
        runtime=runtime,
    )
    runtime.outputs["cls8"] = np.zeros((1, 7, 8, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="output shapes changed"):
        detector.predict(str(image))


def test_hbm_segmentation_maps_all_ten_shuffled_outputs_by_shape(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 64), "gray").save(image)
    detector = S100PHbmDetector(
        "unused.hbm",
        class_names=("leaf",),
        confidence=0.03,
        segmentation=True,
        runtime=FakeSegHbmRuntime(),
    )
    assert detector.decode_output_names == [
        "cls8", "box8", "coef8",
        "cls16", "box16", "coef16",
        "cls32", "box32", "coef32", "proto",
    ]
    assert detector.predict(str(image)) == []


def test_hbm_detector_requires_exact_s100p_y_uv_contract() -> None:
    runtime = FakeHbmRuntime()
    runtime.input_shapes["sanitation"]["images_uv"] = [1, 64, 64, 2]
    with pytest.raises(ValueError, match="UV-plane"):
        S100PHbmDetector(
            "unused.hbm",
            class_names=("litter",),
            confidence=0.11,
            runtime=runtime,
        )


def test_hbm_detector_rejects_nonpositive_max_detections() -> None:
    with pytest.raises(ValueError, match="max_detections"):
        S100PHbmDetector(
            "unused.hbm",
            class_names=("litter",),
            confidence=0.11,
            max_detections=0,
            runtime=FakeHbmRuntime(),
        )


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_hbm_semantic_leaf_supports_single_logit_output_and_nv12(
    tmp_path: Path, layout: str
) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (128, 64), (30, 90, 160)).save(image)
    runtime = FakeSemanticLeafHbmRuntime(layout=layout)
    detector = S100PHbmLeafCoverageDetector(
        "unused.hbm", confidence=0.3, runtime=runtime
    )
    detections = detector.predict(str(image))
    assert len(detections) == 1
    assert detections[0].label == "leaf"
    assert len(detections[0].polygon) >= 4
    assert runtime.last_feed["images_y"].shape == (1, 32, 64, 1)
    assert runtime.last_feed["images_uv"].shape == (1, 16, 32, 2)
    contract = detector.runtime_contract()
    assert contract["task"] == "leaf_coverage_semantic_segmentation"
    assert contract["outputs_declared"][0]["layout"] == layout


def test_hbm_semantic_leaf_rejects_integer_output(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    Image.new("RGB", (64, 32), "gray").save(image)
    detector = S100PHbmLeafCoverageDetector(
        "unused.hbm", runtime=FakeSemanticLeafHbmRuntime(integer=True)
    )
    with pytest.raises(ValueError, match="integer logits"):
        detector.predict(str(image))


def test_hbm_semantic_runtime_contract_is_threshold_invariant() -> None:
    low = S100PHbmLeafCoverageDetector(
        "unused.hbm", confidence=0.01, runtime=FakeSemanticLeafHbmRuntime()
    )
    frozen = S100PHbmLeafCoverageDetector(
        "unused.hbm", confidence=0.45, runtime=FakeSemanticLeafHbmRuntime()
    )
    assert low.runtime_contract() == frozen.runtime_contract()
