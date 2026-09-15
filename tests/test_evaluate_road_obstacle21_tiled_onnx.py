from __future__ import annotations

from sanitation_vision.types import Detection
from tools.evaluate_road_obstacle21_tiled_onnx import (
    build_inference_views,
    translate_detection,
)


def test_landscape_views_are_deterministic_overlap_and_cover_full_image() -> None:
    views = build_inference_views(1280, 720, overlap_fraction_of_width=0.1)
    assert [view.name for view in views] == ["full", "left", "right"]
    assert views[0].crop_xyxy == (0, 0, 1280, 720)
    assert views[1].crop_xyxy == (0, 0, 704, 720)
    assert views[2].crop_xyxy == (576, 0, 1280, 720)
    assert views[1].crop_xyxy[2] - views[2].crop_xyxy[0] == 128


def test_portrait_image_uses_only_full_frame() -> None:
    views = build_inference_views(640, 800, overlap_fraction_of_width=0.1)
    assert len(views) == 1
    assert views[0].crop_xyxy == (0, 0, 640, 800)


def test_translate_detection_preserves_semantics_and_offsets_geometry() -> None:
    source = Detection(
        label="road_hazard",
        score=0.8,
        bbox_xyxy=(1.0, 2.0, 5.0, 7.0),
        polygon=((1.0, 2.0), (5.0, 2.0), (5.0, 7.0)),
        track_id=3,
        dynamic=False,
    )
    translated = translate_detection(source, 100, 20)
    assert translated.label == source.label
    assert translated.score == source.score
    assert translated.track_id == source.track_id
    assert translated.bbox_xyxy == (101.0, 22.0, 105.0, 27.0)
    assert translated.polygon == ((101.0, 22.0), (105.0, 22.0), (105.0, 27.0))


def test_invalid_overlap_is_rejected() -> None:
    for overlap in (-0.01, 0.5):
        try:
            build_inference_views(1280, 720, overlap_fraction_of_width=overlap)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid overlap must fail")
