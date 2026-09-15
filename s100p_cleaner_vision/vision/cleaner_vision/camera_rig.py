from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from typing import Any


CAMERA_RIG_PROTOCOL = "cleaner.camera-rig-preset/1.0"
SUPPORTED_ROLES = frozenset({"front_left", "front", "front_right", "rear", "unresolved"})


def _exact_fields(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} fields are incomplete or unknown")
    return value


def _positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class InferenceSizePreset:
    name: str
    width: int
    height: int
    padding_bgr: tuple[int, int, int]

    @classmethod
    def from_dict(cls, value: Any) -> "InferenceSizePreset":
        payload = _exact_fields(
            value, {"name", "width", "height", "padding_bgr"}, "inference size",
        )
        padding = payload["padding_bgr"]
        if (
            not isinstance(padding, list)
            or len(padding) != 3
            or any(
                not isinstance(item, int)
                or isinstance(item, bool)
                or not 0 <= item <= 255
                for item in padding
            )
        ):
            raise ValueError("inference padding_bgr must contain three bytes")
        name = str(payload["name"]).strip()
        if not name:
            raise ValueError("inference size name must be non-empty")
        return cls(
            name=name,
            width=_positive_int(payload["width"], "inference width"),
            height=_positive_int(payload["height"], "inference height"),
            padding_bgr=tuple(int(item) for item in padding),
        )


@dataclass(frozen=True)
class NativeStreamPreset:
    width: int | None
    height: int | None
    fps: float | None
    pixel_format: str | None

    @classmethod
    def from_dict(cls, value: Any) -> "NativeStreamPreset":
        payload = _exact_fields(
            value, {"width", "height", "fps", "pixel_format"}, "native stream",
        )
        dimensions = (payload["width"], payload["height"])
        if (dimensions[0] is None) != (dimensions[1] is None):
            raise ValueError("native width and height must be resolved together")
        if dimensions[0] is not None:
            _positive_int(dimensions[0], "native width")
            _positive_int(dimensions[1], "native height")
        fps = payload["fps"]
        if fps is not None and (
            isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0.0
        ):
            raise ValueError("native fps must be positive when resolved")
        pixel_format = payload["pixel_format"]
        if pixel_format is not None and not str(pixel_format).strip():
            raise ValueError("native pixel_format must be non-empty when resolved")
        return cls(
            width=dimensions[0],
            height=dimensions[1],
            fps=None if fps is None else float(fps),
            pixel_format=None if pixel_format is None else str(pixel_format),
        )

    @property
    def resolved(self) -> bool:
        return all(
            value is not None
            for value in (self.width, self.height, self.fps, self.pixel_format)
        )


@dataclass(frozen=True)
class CameraChannelPreset:
    channel_id: str
    part_number: str
    marking: str
    assigned_role: str
    assignment_status: str
    assignment_evidence: str
    connector_observation: str
    transport: str
    serializer: str | None
    deserializer: str | None
    sensor: str | None
    capture_backend: str | None
    capture_node: str | None
    native_stream: NativeStreamPreset
    rectification_calibration: str | None
    ground_calibration: str | None
    qualification: dict[str, bool]

    @classmethod
    def from_dict(cls, value: Any) -> "CameraChannelPreset":
        expected = {
            "channel_id", "part_number", "marking", "assigned_role",
            "assignment_status", "assignment_evidence", "connector_observation",
            "transport", "serializer", "deserializer", "sensor",
            "capture_backend", "capture_node", "native_stream",
            "rectification_calibration", "ground_calibration", "qualification",
        }
        payload = _exact_fields(value, expected, "camera channel")
        text_fields = (
            "channel_id", "part_number", "marking", "assignment_status",
            "assignment_evidence", "connector_observation", "transport",
        )
        if any(not str(payload[field]).strip() for field in text_fields):
            raise ValueError("camera channel identity/evidence fields must be non-empty")
        role = str(payload["assigned_role"])
        if role not in SUPPORTED_ROLES:
            raise ValueError("unsupported camera role")
        if payload["assignment_status"] not in {"physically_verified", "unresolved"}:
            raise ValueError("unsupported camera role assignment status")
        if role == "unresolved" and payload["assignment_status"] != "unresolved":
            raise ValueError("unresolved role requires unresolved assignment status")
        if role != "unresolved" and payload["assignment_status"] != "physically_verified":
            raise ValueError("assigned role requires physical verification")
        optional_text = (
            "serializer", "deserializer", "sensor", "capture_backend", "capture_node",
            "rectification_calibration", "ground_calibration",
        )
        for field in optional_text:
            item = payload[field]
            if item is not None and not str(item).strip():
                raise ValueError(f"{field} must be null or non-empty")
        qualification = _exact_fields(
            payload["qualification"],
            {
                "electrical_link_verified", "stream_verified",
                "intrinsics_qualified", "extrinsics_qualified",
            },
            "camera qualification",
        )
        if any(type(item) is not bool for item in qualification.values()):
            raise ValueError("camera qualification flags must be boolean")
        return cls(
            channel_id=str(payload["channel_id"]),
            part_number=str(payload["part_number"]),
            marking=str(payload["marking"]),
            assigned_role=role,
            assignment_status=str(payload["assignment_status"]),
            assignment_evidence=str(payload["assignment_evidence"]),
            connector_observation=str(payload["connector_observation"]),
            transport=str(payload["transport"]),
            serializer=None if payload["serializer"] is None else str(payload["serializer"]),
            deserializer=None if payload["deserializer"] is None else str(payload["deserializer"]),
            sensor=None if payload["sensor"] is None else str(payload["sensor"]),
            capture_backend=None if payload["capture_backend"] is None else str(payload["capture_backend"]),
            capture_node=None if payload["capture_node"] is None else str(payload["capture_node"]),
            native_stream=NativeStreamPreset.from_dict(payload["native_stream"]),
            rectification_calibration=(
                None if payload["rectification_calibration"] is None
                else str(payload["rectification_calibration"])
            ),
            ground_calibration=(
                None if payload["ground_calibration"] is None
                else str(payload["ground_calibration"])
            ),
            qualification={key: bool(item) for key, item in qualification.items()},
        )

    @property
    def capture_ready(self) -> bool:
        """Whether the channel is qualified for dataset capture only.

        Intrinsics/extrinsics are deliberately not required here.  A channel may
        record traceable training data before it is allowed to localize anything
        into base_link/map.  Runtime mapping continues to use ``runtime_ready``.
        """
        node = None if self.capture_node is None else PurePosixPath(self.capture_node)
        node_is_under_dev = (
            node is not None
            and node.is_absolute()
            and len(node.parts) >= 3
            and node.parts[1] == "dev"
        )
        return (
            self.assigned_role != "unresolved"
            and self.assignment_status == "physically_verified"
            and self.transport != "unresolved"
            and self.capture_backend == "opencv-v4l2"
            and node_is_under_dev
            and self.native_stream.resolved
            and self.qualification["electrical_link_verified"]
            and self.qualification["stream_verified"]
        )

    @property
    def runtime_ready(self) -> bool:
        return (
            self.assigned_role != "unresolved"
            and self.transport != "unresolved"
            and self.serializer is not None
            and self.deserializer is not None
            and self.sensor is not None
            and self.capture_backend is not None
            and self.capture_node is not None
            and self.native_stream.resolved
            and self.rectification_calibration is not None
            and self.ground_calibration is not None
            and all(self.qualification.values())
        )


@dataclass(frozen=True)
class CameraRigPreset:
    rig_id: str
    desired_roles: tuple[str, ...]
    cameras: tuple[CameraChannelPreset, ...]
    inference_sizes: tuple[InferenceSizePreset, ...]
    default_inference_size: str
    preserve_aspect_ratio: bool
    rectify_before_resize: bool
    timestamp_source: str
    maximum_pairing_skew_ms: float | None
    source_path: Path

    @classmethod
    def from_file(cls, path: str | Path) -> "CameraRigPreset":
        source = Path(path).resolve()
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("camera rig preset is not valid UTF-8 JSON") from exc
        expected = {
            "protocol", "rig_id", "desired_roles", "cameras", "inference",
            "synchronization", "notes",
        }
        payload = _exact_fields(payload, expected, "camera rig preset")
        if payload["protocol"] != CAMERA_RIG_PROTOCOL:
            raise ValueError("unsupported camera rig preset protocol")
        rig_id = str(payload["rig_id"]).strip()
        if not rig_id:
            raise ValueError("camera rig_id must be non-empty")
        desired = payload["desired_roles"]
        canonical_front = ("front_left", "front", "front_right")
        canonical_four = canonical_front + ("rear",)
        if not isinstance(desired, list) or tuple(desired) not in {
            canonical_front, canonical_four,
        }:
            raise ValueError("camera desired roles must be canonical front-three or front-three-plus-rear")
        if (
            not isinstance(payload["cameras"], list)
            or len(payload["cameras"]) != len(desired)
        ):
            raise ValueError("camera rig channel count must match desired roles")
        cameras = tuple(CameraChannelPreset.from_dict(item) for item in payload["cameras"])
        channel_ids = [item.channel_id for item in cameras]
        if len(set(channel_ids)) != len(channel_ids):
            raise ValueError("camera channel IDs must be unique")
        # A part number identifies a module design, not one physical unit.
        # Symmetric rigs legitimately reuse one part number on both sides;
        # channel_id and the port/role evidence identify each instance.
        assigned = [item.assigned_role for item in cameras if item.assigned_role != "unresolved"]
        if len(set(assigned)) != len(assigned):
            raise ValueError("resolved camera roles must be unique")

        inference = _exact_fields(
            payload["inference"],
            {
                "sizes", "default_size", "preserve_aspect_ratio",
                "rectify_before_resize",
            },
            "camera inference preset",
        )
        if not isinstance(inference["sizes"], list) or not inference["sizes"]:
            raise ValueError("at least one inference size is required")
        sizes = tuple(InferenceSizePreset.from_dict(item) for item in inference["sizes"])
        size_names = [item.name for item in sizes]
        if len(set(size_names)) != len(size_names):
            raise ValueError("inference size names must be unique")
        default_size = str(inference["default_size"])
        if default_size not in size_names:
            raise ValueError("default inference size is not declared")
        if type(inference["preserve_aspect_ratio"]) is not bool:
            raise ValueError("preserve_aspect_ratio must be boolean")
        if inference["preserve_aspect_ratio"] is not True:
            raise ValueError("camera inference must preserve aspect ratio")
        if type(inference["rectify_before_resize"]) is not bool:
            raise ValueError("rectify_before_resize must be boolean")
        if inference["rectify_before_resize"] is not True:
            raise ValueError("camera frames must be rectified before detector resizing")

        sync = _exact_fields(
            payload["synchronization"],
            {"timestamp_source", "maximum_pairing_skew_ms"},
            "camera synchronization preset",
        )
        if sync["timestamp_source"] not in {"unresolved", "capture_monotonic_ns"}:
            raise ValueError("unsupported camera timestamp source")
        skew = sync["maximum_pairing_skew_ms"]
        if skew is not None and (
            isinstance(skew, bool) or not isinstance(skew, (int, float)) or skew <= 0.0
        ):
            raise ValueError("maximum_pairing_skew_ms must be positive when resolved")
        if not isinstance(payload["notes"], list) or any(
            not isinstance(item, str) or not item.strip() for item in payload["notes"]
        ):
            raise ValueError("camera rig notes must be a string list")
        return cls(
            rig_id=rig_id,
            desired_roles=tuple(str(item) for item in desired),
            cameras=cameras,
            inference_sizes=sizes,
            default_inference_size=default_size,
            preserve_aspect_ratio=True,
            rectify_before_resize=True,
            timestamp_source=str(sync["timestamp_source"]),
            maximum_pairing_skew_ms=None if skew is None else float(skew),
            source_path=source,
        )

    @property
    def unresolved_roles(self) -> tuple[str, ...]:
        assigned = {item.assigned_role for item in self.cameras}
        return tuple(role for role in self.desired_roles if role not in assigned)

    @property
    def capture_ready(self) -> bool:
        nodes = [item.capture_node for item in self.cameras]
        return (
            not self.unresolved_roles
            and all(item.capture_ready for item in self.cameras)
            and len(set(nodes)) == len(nodes)
            and self.timestamp_source == "capture_monotonic_ns"
            and self.maximum_pairing_skew_ms is not None
        )

    @property
    def runtime_ready(self) -> bool:
        return (
            not self.unresolved_roles
            and all(item.runtime_ready for item in self.cameras)
            and self.timestamp_source == "capture_monotonic_ns"
            and self.maximum_pairing_skew_ms is not None
        )

    def inference_size(self, name: str | None = None) -> InferenceSizePreset:
        selected = self.default_inference_size if name is None else name
        for item in self.inference_sizes:
            if item.name == selected:
                return item
        raise KeyError(f"unknown inference size preset: {selected}")

    def require_runtime_ready(self) -> None:
        if self.runtime_ready:
            return
        channels = [item.channel_id for item in self.cameras if not item.runtime_ready]
        raise RuntimeError(
            "camera rig is not runtime-qualified; unresolved_roles="
            f"{list(self.unresolved_roles)}, unqualified_channels={channels}"
        )

    def require_capture_ready(self) -> None:
        if self.capture_ready:
            return
        channels = [item.channel_id for item in self.cameras if not item.capture_ready]
        raise RuntimeError(
            "camera rig is not capture-qualified; unresolved_roles="
            f"{list(self.unresolved_roles)}, unqualified_channels={channels}"
        )
