from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import re
from typing import Any, Iterable


PROTOCOL = "cleaner.vision-detections/1.0"
_TRACK_ID = re.compile(r"^track-[0-9]{6,}$")


def _require_keys(value: Any, *, required: set[str], optional: set[str] = set()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("protocol value must be an object")
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing:
        raise ValueError(f"protocol object is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"protocol object has unknown fields: {sorted(unknown)}")
    return value


def _finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


@dataclass(frozen=True)
class Position:
    valid: bool
    frame: str | None = None
    x_m: float | None = None
    y_m: float | None = None
    z_m: float | None = None
    method: str = "not_localized"
    confidence: float | None = None

    @classmethod
    def invalid(cls, method: str = "not_localized") -> "Position":
        return cls(valid=False, method=method)

    def validate(self) -> None:
        if not isinstance(self.valid, bool):
            raise ValueError("position.valid must be boolean")
        if not self.method.strip():
            raise ValueError("position.method must be non-empty")
        coordinates = (self.x_m, self.y_m, self.z_m)
        if not self.valid:
            if self.frame is not None or any(value is not None for value in coordinates):
                raise ValueError("an invalid position must not contain a frame or coordinates")
            if self.confidence is not None:
                raise ValueError("an invalid position must not contain confidence")
            return
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError("a valid position requires a frame")
        if any(value is None for value in coordinates) or not _finite(coordinates):
            raise ValueError("a valid position requires finite x/y/z coordinates")
        if self.confidence is None or not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("a valid position requires confidence in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload: dict[str, Any] = {"valid": self.valid, "method": self.method}
        if self.valid:
            payload.update(
                frame=self.frame,
                x_m=float(self.x_m),
                y_m=float(self.y_m),
                z_m=float(self.z_m),
                confidence=float(self.confidence),
            )
        return payload

    @classmethod
    def from_dict(cls, value: Any) -> "Position":
        raw = _require_keys(
            value,
            required={"valid", "method"},
            optional={"frame", "x_m", "y_m", "z_m", "confidence"},
        )
        result = cls(
            valid=raw["valid"],
            frame=raw.get("frame"),
            x_m=raw.get("x_m"),
            y_m=raw.get("y_m"),
            z_m=raw.get("z_m"),
            method=raw["method"],
            confidence=raw.get("confidence"),
        )
        result.validate()
        return result


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int

    def validate(self) -> None:
        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or not isinstance(self.height, int)
            or isinstance(self.height, bool)
        ):
            raise ValueError("image dimensions must be integers")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")


@dataclass(frozen=True)
class ModelInfo:
    name: str
    version: str
    input_width: int
    input_height: int
    runtime: str
    sha256: str | None = None

    def validate(self) -> None:
        if not self.name.strip() or not self.version.strip() or not self.runtime.strip():
            raise ValueError("model name, version and runtime must be non-empty")
        if (
            not isinstance(self.input_width, int)
            or isinstance(self.input_width, bool)
            or not isinstance(self.input_height, int)
            or isinstance(self.input_height, bool)
            or self.input_width <= 0
            or self.input_height <= 0
        ):
            raise ValueError("model input dimensions must be positive")
        if self.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("model sha256 must be 64 lowercase hexadecimal characters")


@dataclass(frozen=True)
class Timing:
    preprocess: float
    inference: float
    postprocess: float
    tracking: float
    total: float

    def validate(self) -> None:
        values = tuple(asdict(self).values())
        if not _finite(values) or any(float(value) < 0.0 for value in values):
            raise ValueError("timings must be finite and nonnegative")
        if self.total + 1e-6 < sum(values[:-1]):
            raise ValueError("timing.total cannot be smaller than its stages")

    def to_dict(self) -> dict[str, float]:
        self.validate()
        return {key: float(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class Detection:
    track_id: str
    class_id: int
    class_name: str
    score: float
    bbox_xyxy_px: tuple[float, float, float, float]
    bbox_xyxy_norm: tuple[float, float, float, float]
    position: Position
    polygon_xy_px: tuple[tuple[float, float], ...] = ()
    polygon_xy_norm: tuple[tuple[float, float], ...] = ()

    def validate(self, image: ImageInfo, allowed_classes: dict[int, str] | None = None) -> None:
        image.validate()
        if not _TRACK_ID.fullmatch(self.track_id):
            raise ValueError("track_id must match track-<six or more digits>")
        if not isinstance(self.class_id, int) or isinstance(self.class_id, bool) or self.class_id < 0:
            raise ValueError("class_id must be a nonnegative integer")
        if not self.class_name.strip():
            raise ValueError("class_name must be non-empty")
        if allowed_classes is not None and allowed_classes.get(self.class_id) != self.class_name:
            raise ValueError("class id/name is not present in the versioned class table")
        if not math.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("detection score must be in [0, 1]")
        if len(self.bbox_xyxy_px) != 4 or not _finite(self.bbox_xyxy_px):
            raise ValueError("pixel bbox must contain four finite values")
        x1, y1, x2, y2 = self.bbox_xyxy_px
        if not (0.0 <= x1 < x2 <= image.width and 0.0 <= y1 < y2 <= image.height):
            raise ValueError("pixel bbox lies outside the image or has zero area")
        expected = (x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height)
        if len(self.bbox_xyxy_norm) != 4 or not _finite(self.bbox_xyxy_norm):
            raise ValueError("normalized bbox must contain four finite values")
        if any(abs(left - right) > 1e-6 for left, right in zip(expected, self.bbox_xyxy_norm)):
            raise ValueError("normalized bbox does not match pixel bbox")
        if bool(self.polygon_xy_px) != bool(self.polygon_xy_norm):
            raise ValueError("pixel and normalized polygons must both be present or absent")
        if self.polygon_xy_px:
            if len(self.polygon_xy_px) < 3 or len(self.polygon_xy_norm) != len(self.polygon_xy_px):
                raise ValueError("detection polygon requires matching arrays with at least three points")
            for pixel, normalized in zip(self.polygon_xy_px, self.polygon_xy_norm):
                if len(pixel) != 2 or len(normalized) != 2 or not _finite((*pixel, *normalized)):
                    raise ValueError("detection polygon points must be finite UV pairs")
                u, v = pixel
                expected_norm = (u / image.width, v / image.height)
                if not (x1 - 1e-6 <= u <= x2 + 1e-6 and y1 - 1e-6 <= v <= y2 + 1e-6):
                    raise ValueError("detection polygon must lie within its bbox")
                if any(abs(left - right) > 1e-6 for left, right in zip(expected_norm, normalized)):
                    raise ValueError("normalized polygon does not match pixel polygon")
        self.position.validate()

    def to_dict(self, image: ImageInfo, allowed_classes: dict[int, str] | None = None) -> dict[str, Any]:
        self.validate(image, allowed_classes)
        payload = {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": float(self.score),
            "bbox_xyxy_px": [float(value) for value in self.bbox_xyxy_px],
            "bbox_xyxy_norm": [float(value) for value in self.bbox_xyxy_norm],
            "position": self.position.to_dict(),
        }
        if self.polygon_xy_px:
            payload["polygon_xy_px"] = [
                [float(u), float(v)] for u, v in self.polygon_xy_px
            ]
            payload["polygon_xy_norm"] = [
                [float(u), float(v)] for u, v in self.polygon_xy_norm
            ]
        return payload

    @classmethod
    def from_dict(
        cls,
        value: Any,
        *,
        image: ImageInfo,
        allowed_classes: dict[int, str] | None = None,
    ) -> "Detection":
        raw = _require_keys(value, required={
            "track_id", "class_id", "class_name", "score",
            "bbox_xyxy_px", "bbox_xyxy_norm", "position",
        }, optional={"polygon_xy_px", "polygon_xy_norm"})
        try:
            result = cls(
                track_id=raw["track_id"],
                class_id=raw["class_id"],
                class_name=raw["class_name"],
                score=raw["score"],
                bbox_xyxy_px=tuple(raw["bbox_xyxy_px"]),
                bbox_xyxy_norm=tuple(raw["bbox_xyxy_norm"]),
                position=Position.from_dict(raw["position"]),
                polygon_xy_px=tuple(tuple(point) for point in raw.get("polygon_xy_px", ())),
                polygon_xy_norm=tuple(tuple(point) for point in raw.get("polygon_xy_norm", ())),
            )
        except TypeError as exc:
            raise ValueError("detection arrays are invalid") from exc
        result.validate(image, allowed_classes)
        return result


@dataclass(frozen=True)
class FrameDetections:
    source: str
    frame_id: str
    frame_seq: int
    capture_monotonic_ns: int
    publish_monotonic_ns: int
    image: ImageInfo
    model: ModelInfo
    detections: tuple[Detection, ...]
    timing_ms: Timing
    protocol: str = PROTOCOL

    def validate(self, allowed_classes: dict[int, str] | None = None) -> None:
        if self.protocol != PROTOCOL:
            raise ValueError(f"unsupported protocol: {self.protocol}")
        if not self.source.strip() or not self.frame_id.strip():
            raise ValueError("source and frame_id must be non-empty")
        if not isinstance(self.frame_seq, int) or isinstance(self.frame_seq, bool) or self.frame_seq < 0:
            raise ValueError("frame_seq must be a nonnegative integer")
        if (
            not isinstance(self.capture_monotonic_ns, int)
            or isinstance(self.capture_monotonic_ns, bool)
            or not isinstance(self.publish_monotonic_ns, int)
            or isinstance(self.publish_monotonic_ns, bool)
            or self.capture_monotonic_ns < 0
            or self.publish_monotonic_ns < self.capture_monotonic_ns
        ):
            raise ValueError("monotonic timestamps are invalid")
        self.image.validate()
        self.model.validate()
        self.timing_ms.validate()
        track_ids: set[str] = set()
        for detection in self.detections:
            detection.validate(self.image, allowed_classes)
            if detection.track_id in track_ids:
                raise ValueError("track_id values must be unique within one frame")
            track_ids.add(detection.track_id)

    def to_dict(self, allowed_classes: dict[int, str] | None = None) -> dict[str, Any]:
        self.validate(allowed_classes)
        model = asdict(self.model)
        if model["sha256"] is None:
            model.pop("sha256")
        return {
            "protocol": self.protocol,
            "source": self.source,
            "frame_id": self.frame_id,
            "frame_seq": self.frame_seq,
            "capture_monotonic_ns": self.capture_monotonic_ns,
            "publish_monotonic_ns": self.publish_monotonic_ns,
            "image": asdict(self.image),
            "model": model,
            "detections": [item.to_dict(self.image, allowed_classes) for item in self.detections],
            "timing_ms": self.timing_ms.to_dict(),
        }

    def to_json(self, allowed_classes: dict[int, str] | None = None) -> str:
        return json.dumps(
            self.to_dict(allowed_classes),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(
        cls,
        value: Any,
        *,
        allowed_classes: dict[int, str] | None = None,
    ) -> "FrameDetections":
        raw = _require_keys(value, required={
            "protocol", "source", "frame_id", "frame_seq",
            "capture_monotonic_ns", "publish_monotonic_ns", "image",
            "model", "detections", "timing_ms",
        })
        image_raw = _require_keys(raw["image"], required={"width", "height"})
        image = ImageInfo(image_raw["width"], image_raw["height"])
        model_raw = _require_keys(
            raw["model"],
            required={"name", "version", "input_width", "input_height", "runtime"},
            optional={"sha256"},
        )
        timing_raw = _require_keys(
            raw["timing_ms"],
            required={"preprocess", "inference", "postprocess", "tracking", "total"},
        )
        if not isinstance(raw["detections"], list):
            raise ValueError("detections must be an array")
        result = cls(
            protocol=raw["protocol"],
            source=raw["source"],
            frame_id=raw["frame_id"],
            frame_seq=raw["frame_seq"],
            capture_monotonic_ns=raw["capture_monotonic_ns"],
            publish_monotonic_ns=raw["publish_monotonic_ns"],
            image=image,
            model=ModelInfo(**model_raw),
            detections=tuple(
                Detection.from_dict(item, image=image, allowed_classes=allowed_classes)
                for item in raw["detections"]
            ),
            timing_ms=Timing(**timing_raw),
        )
        result.validate(allowed_classes)
        return result

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        allowed_classes: dict[int, str] | None = None,
    ) -> "FrameDetections":
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("vision message is not valid JSON") from exc
        return cls.from_dict(value, allowed_classes=allowed_classes)
