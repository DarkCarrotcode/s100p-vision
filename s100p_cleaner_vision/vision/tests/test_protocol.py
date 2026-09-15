from __future__ import annotations

import json
import unittest

from cleaner_vision.protocol import (
    Detection,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    Position,
    Timing,
)


class ProtocolTests(unittest.TestCase):
    def make_event(self) -> FrameDetections:
        image = ImageInfo(1280, 720)
        detection = Detection(
            track_id="track-000042",
            class_id=0,
            class_name="litter",
            score=0.91,
            bbox_xyxy_px=(320.0, 180.0, 640.0, 360.0),
            bbox_xyxy_norm=(0.25, 0.25, 0.5, 0.5),
            position=Position.invalid("calibration_unavailable"),
        )
        return FrameDetections(
            source="camera_front",
            frame_id="camera_front_optical_frame",
            frame_seq=7,
            capture_monotonic_ns=1000,
            publish_monotonic_ns=1100,
            image=image,
            model=ModelInfo("garbage-yolo", "v1", 640, 640, "test"),
            detections=(detection,),
            timing_ms=Timing(1.0, 2.0, 1.0, 0.5, 4.5),
        )

    def test_round_trip_json_has_fixed_protocol(self) -> None:
        text = self.make_event().to_json({0: "litter"})
        payload = json.loads(text)
        self.assertEqual(payload["protocol"], "cleaner.vision-detections/1.0")
        self.assertFalse(payload["detections"][0]["position"]["valid"])
        self.assertNotIn("x_m", payload["detections"][0]["position"])
        decoded = FrameDetections.from_json(text, allowed_classes={0: "litter"})
        self.assertEqual(decoded, self.make_event())

    def test_unknown_fields_are_rejected_on_decode(self) -> None:
        payload = self.make_event().to_dict({0: "litter"})
        payload["execute"] = True
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            FrameDetections.from_dict(payload, allowed_classes={0: "litter"})

    def test_position_valid_is_strict_boolean(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            Position(valid=1, method="not_localized").validate()

    def test_unvalidated_map_coordinate_cannot_be_hidden_in_invalid_position(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid position"):
            Position(valid=False, frame="map", x_m=1.0, y_m=2.0, z_m=0.0).validate()

    def test_bbox_normalization_must_match(self) -> None:
        event = self.make_event()
        bad = Detection(
            **{**event.detections[0].__dict__, "bbox_xyxy_norm": (0.0, 0.0, 1.0, 1.0)}
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            bad.validate(event.image)

    def test_class_table_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "class id/name"):
            self.make_event().validate({0: "fallen_leaf"})

    def test_publish_time_cannot_precede_capture(self) -> None:
        event = self.make_event()
        bad = FrameDetections(**{**event.__dict__, "publish_monotonic_ns": 999})
        with self.assertRaisesRegex(ValueError, "timestamps"):
            bad.validate()

    def test_optional_segmentation_polygon_round_trips_without_breaking_bbox_only(self) -> None:
        event = self.make_event()
        polygon = ((320.0, 180.0), (640.0, 180.0), (640.0, 360.0), (320.0, 360.0))
        detection = Detection(
            **{
                **event.detections[0].__dict__,
                "polygon_xy_px": polygon,
                "polygon_xy_norm": tuple((u / 1280, v / 720) for u, v in polygon),
            }
        )
        segmented = FrameDetections(**{**event.__dict__, "detections": (detection,)})
        text = segmented.to_json({0: "litter"})
        payload = json.loads(text)
        self.assertEqual(len(payload["detections"][0]["polygon_xy_px"]), 4)
        self.assertEqual(
            FrameDetections.from_json(text, allowed_classes={0: "litter"}),
            segmented,
        )
        self.assertNotIn("polygon_xy_px", event.to_dict()["detections"][0])

    def test_polygon_must_be_paired_normalized_and_inside_bbox(self) -> None:
        event = self.make_event()
        base = event.detections[0].__dict__
        with self.assertRaisesRegex(ValueError, "both be present"):
            Detection(**{**base, "polygon_xy_px": ((320, 180), (640, 180), (640, 360))}).validate(event.image)
        with self.assertRaisesRegex(ValueError, "within its bbox"):
            Detection(**{
                **base,
                "polygon_xy_px": ((0, 0), (640, 180), (640, 360)),
                "polygon_xy_norm": ((0, 0), (0.5, 0.25), (0.5, 0.5)),
            }).validate(event.image)


if __name__ == "__main__":
    unittest.main()
