from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


TOPOLOGY_PROTOCOL = "cleaner.hbn-camera-topology/1.0"
CATALOG_PROTOCOL = "cleaner.installed-camera-extra-modes/1.0"
PORTS = ("J2100_A", "J2100_B", "J2100_C", "J2100_D")
PORT_LINK_INDEX = {port: index for index, port in enumerate(PORTS)}
FRONT_ROLES = ("front_left", "front", "front_right")
ROLES = FRONT_ROLES + ("rear",)
MAXIMUM_CAPTURE_PAIRING_SKEW_MS = 20.0
CONNECTION_STATES = {
    "unresolved",
    "physically_bound_unverified",
    "linked_unassigned",
    "connected_bound",
    "empty",
}
QUALIFICATION_FIELDS = {
    "electrical_link_verified",
    "physical_mapping_verified",
    "supplier_profile_verified",
    "stable_stream_verified",
}
PORT_FIELDS = {
    "port",
    "connection_status",
    "part_number",
    "assigned_role",
    "physical_mapping_evidence",
    "serializer",
    "sensor_plugin",
    "extra_mode",
    "mode_name",
    "profile_evidence",
    "link_port",
    "virtual_channel",
    "native_input_format",
    "normalized_output_format",
    "width",
    "height",
    "fps",
    "qualification",
}


def _exact(value: Any, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} fields do not match the strict schema")
    return value


def _optional_text(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{label} must be null or bounded non-empty text")
    return value


def _optional_int(value: Any, label: str, minimum: int, maximum: int) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise ValueError(f"{label} is outside its valid integer range")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class HbnCameraPort:
    port: str
    connection_status: str
    part_number: str | None
    assigned_role: str | None
    physical_mapping_evidence: str | None
    serializer: str | None
    sensor_plugin: str | None
    extra_mode: int | None
    mode_name: str | None
    profile_evidence: str | None
    link_port: int | None
    virtual_channel: int | None
    native_input_format: str | None
    normalized_output_format: str | None
    width: int | None
    height: int | None
    fps: int | None
    qualification: dict[str, bool]

    @classmethod
    def from_mapping(cls, value: Any) -> "HbnCameraPort":
        payload = _exact(value, PORT_FIELDS, "HBN camera port")
        port = payload["port"]
        if port not in PORTS:
            raise ValueError("unsupported J2100 port")
        state = payload["connection_status"]
        if state not in CONNECTION_STATES:
            raise ValueError("unsupported connection_status")
        part = _optional_text(payload["part_number"], "part_number")
        role = payload["assigned_role"]
        if role is not None and role not in ROLES:
            raise ValueError("unsupported assigned_role")
        mapping_evidence = _optional_text(
            payload["physical_mapping_evidence"], "physical_mapping_evidence"
        )
        serializer = _optional_text(payload["serializer"], "serializer")
        plugin = _optional_text(payload["sensor_plugin"], "sensor_plugin")
        extra_mode = _optional_int(payload["extra_mode"], "extra_mode", 0, 255)
        mode_name = _optional_text(payload["mode_name"], "mode_name")
        profile_evidence = _optional_text(payload["profile_evidence"], "profile_evidence")
        link_port = _optional_int(payload["link_port"], "link_port", 0, 3)
        virtual_channel = _optional_int(payload["virtual_channel"], "virtual_channel", 0, 3)
        native = _optional_text(payload["native_input_format"], "native_input_format")
        normalized = _optional_text(
            payload["normalized_output_format"], "normalized_output_format"
        )
        width = _optional_int(payload["width"], "width", 2, 8192)
        height = _optional_int(payload["height"], "height", 2, 8192)
        fps = _optional_int(payload["fps"], "fps", 1, 240)
        qualification = _exact(payload["qualification"], QUALIFICATION_FIELDS, "port qualification")
        if any(type(item) is not bool for item in qualification.values()):
            raise ValueError("port qualification values must be booleans")
        electrical = qualification["electrical_link_verified"]
        mapped = qualification["physical_mapping_verified"]
        profiled = qualification["supplier_profile_verified"]
        streaming = qualification["stable_stream_verified"]
        identity_values = (part, role, mapping_evidence)
        profile_values = (
            plugin, extra_mode, mode_name, profile_evidence, link_port, virtual_channel,
            native, normalized, width, height, fps,
        )
        if state in {"unresolved", "empty"} and any(qualification.values()):
            raise ValueError("unresolved/empty ports cannot claim qualification")
        if state == "unresolved" and any(
            item is not None for item in identity_values + profile_values + (serializer,)
        ):
            raise ValueError("unresolved port must not carry camera identity or profile")
        if state == "empty" and any(item is not None for item in identity_values + profile_values + (serializer,)):
            raise ValueError("empty port must not carry camera identity or profile")
        if state == "linked_unassigned":
            if not electrical or serializer is None or any(item is not None for item in identity_values):
                raise ValueError("linked_unassigned requires only verified link and serializer identity")
            if any(item is not None for item in profile_values):
                raise ValueError("linked_unassigned cannot carry an unbound supplier profile")
            if mapped or profiled or streaming:
                raise ValueError("linked_unassigned cannot claim mapping, profile or stream")
        if state == "physically_bound_unverified":
            if any(item is None for item in identity_values):
                raise ValueError(
                    "physically_bound_unverified requires part, role and mapping evidence"
                )
            if serializer is not None or any(item is not None for item in profile_values):
                raise ValueError(
                    "physically_bound_unverified cannot claim electrical or supplier profile data"
                )
            if any(qualification.values()):
                raise ValueError(
                    "physically_bound_unverified cannot claim qualification"
                )
        if state == "connected_bound" and not mapped:
            raise ValueError("connected_bound requires verified physical mapping")
        if mapped:
            if state != "connected_bound" or any(item is None for item in identity_values):
                raise ValueError("physical mapping requires bound part, role and evidence")
            if not electrical:
                raise ValueError("physical mapping requires an electrical link")
        if profiled:
            if not mapped or any(item is None for item in profile_values):
                raise ValueError("supplier profile requires complete mapped mode and routing")
            if link_port != PORT_LINK_INDEX[port]:
                raise ValueError("J2100 port and physical GMSL link index do not match")
            if normalized != "NV12":
                raise ValueError("algorithm-facing HBN output must be NV12")
            if width is not None and width % 2 or height is not None and height % 2:
                raise ValueError("NV12 width and height must be even")
        if streaming and not profiled:
            raise ValueError("stable stream requires a verified supplier profile")
        return cls(
            port, state, part, role, mapping_evidence, serializer, plugin, extra_mode,
            mode_name, profile_evidence, link_port, virtual_channel, native, normalized,
            width, height, fps, dict(qualification),
        )

    @property
    def probe_ready(self) -> bool:
        return all((
            self.qualification["electrical_link_verified"],
            self.qualification["physical_mapping_verified"],
            self.qualification["supplier_profile_verified"],
        ))

    @property
    def capture_ready(self) -> bool:
        return self.probe_ready and self.qualification["stable_stream_verified"]


@dataclass(frozen=True)
class HbnCameraTopology:
    topology_id: str
    ports: tuple[HbnCameraPort, ...]
    timestamp_source: str
    hardware_fsync_verified: bool
    maximum_pairing_skew_ms: float | None
    catalog_path: Path
    catalog_sha256: str
    source_path: Path

    @classmethod
    def from_files(
        cls, topology_path: str | Path, catalog_path: str | Path
    ) -> "HbnCameraTopology":
        source = Path(topology_path).resolve()
        catalog_file = Path(catalog_path).resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        payload = _exact(
            payload,
            {"protocol", "topology_id", "catalog", "ports", "synchronization", "notes"},
            "HBN topology",
        )
        if payload["protocol"] != TOPOLOGY_PROTOCOL:
            raise ValueError("unsupported HBN topology protocol")
        topology_id = payload["topology_id"]
        if not isinstance(topology_id, str) or not topology_id.strip():
            raise ValueError("topology_id must be non-empty")
        binding = _exact(payload["catalog"], {"path", "sha256"}, "catalog binding")
        if (
            not isinstance(binding["path"], str)
            or Path(binding["path"]).name != binding["path"]
            or binding["path"] != catalog_file.name
        ):
            raise ValueError("catalog path binding must match the supplied local catalog filename")
        if not isinstance(binding["sha256"], str) or len(binding["sha256"]) != 64:
            raise ValueError("catalog SHA-256 is invalid")
        actual_catalog_sha = _sha256(catalog_file)
        if actual_catalog_sha != binding["sha256"]:
            raise ValueError("installed camera mode catalog hash mismatch")
        catalog = json.loads(catalog_file.read_text(encoding="utf-8"))
        if catalog.get("schema") != CATALOG_PROTOCOL:
            raise ValueError("unsupported installed camera mode catalog")
        if not isinstance(payload["ports"], list) or len(payload["ports"]) != len(PORTS):
            raise ValueError("topology requires all four J2100 port records")
        ports = tuple(HbnCameraPort.from_mapping(item) for item in payload["ports"])
        if tuple(item.port for item in ports) != PORTS:
            raise ValueError("J2100 ports must be listed in A/B/C/D order")
        installed_modes = {
            (plugin, mode["extra_mode"]): mode["name"]
            for plugin, plugin_payload in catalog["plugins"].items()
            for mode in plugin_payload["modes"]
        }
        for item in ports:
            if item.qualification["supplier_profile_verified"]:
                key = (item.sensor_plugin, item.extra_mode)
                if installed_modes.get(key) != item.mode_name:
                    raise ValueError("supplier profile is absent or mismatched in bound catalog")
        sync = _exact(
            payload["synchronization"],
            {"timestamp_source", "hardware_fsync_verified", "maximum_pairing_skew_ms"},
            "HBN synchronization",
        )
        if sync["timestamp_source"] not in {"unresolved", "host_monotonic", "vin_hardware"}:
            raise ValueError("unsupported HBN timestamp source")
        if type(sync["hardware_fsync_verified"]) is not bool:
            raise ValueError("hardware_fsync_verified must be boolean")
        skew = sync["maximum_pairing_skew_ms"]
        if skew is not None and (
            isinstance(skew, bool) or not isinstance(skew, (int, float)) or skew <= 0
        ):
            raise ValueError("maximum_pairing_skew_ms must be positive")
        if sync["hardware_fsync_verified"] and (
            sync["timestamp_source"] != "vin_hardware" or skew is None
        ):
            raise ValueError("verified FSYNC requires VIN timestamps and measured skew")
        if not isinstance(payload["notes"], list) or any(
            not isinstance(item, str) or not item for item in payload["notes"]
        ):
            raise ValueError("topology notes must be non-empty strings")
        return cls(
            topology_id,
            ports,
            sync["timestamp_source"],
            sync["hardware_fsync_verified"],
            None if skew is None else float(skew),
            catalog_file,
            actual_catalog_sha,
            source,
        )

    def port(self, name: str) -> HbnCameraPort:
        for item in self.ports:
            if item.port == name:
                return item
        raise KeyError(name)

    def require_probe_ready(self, name: str) -> HbnCameraPort:
        item = self.port(name)
        if not item.probe_ready:
            raise RuntimeError(f"{name} is not ready for an explicit supplier-profile probe")
        return item

    @property
    def three_camera_capture_ready(self) -> bool:
        cameras = tuple(item for item in self.ports if item.connection_status != "empty")
        if len(cameras) != 3 or not all(item.capture_ready for item in cameras):
            return False
        if {item.assigned_role for item in cameras} != set(FRONT_ROLES):
            return False
        if any(item.part_number is None for item in cameras):
            return False
        if len({item.link_port for item in cameras}) != 3:
            return False
        if len({item.virtual_channel for item in cameras}) != 3:
            return False
        return (
            self.timestamp_source == "vin_hardware"
            and self.maximum_pairing_skew_ms is not None
            and self.maximum_pairing_skew_ms <= MAXIMUM_CAPTURE_PAIRING_SKEW_MS
        )

    @property
    def four_camera_capture_ready(self) -> bool:
        cameras = tuple(item for item in self.ports if item.connection_status != "empty")
        if len(cameras) != 4 or not all(item.capture_ready for item in cameras):
            return False
        if {item.assigned_role for item in cameras} != set(ROLES):
            return False
        if any(item.part_number is None for item in cameras):
            return False
        if len({item.link_port for item in cameras}) != 4:
            return False
        if len({item.virtual_channel for item in cameras}) != 4:
            return False
        return (
            self.timestamp_source == "vin_hardware"
            and self.maximum_pairing_skew_ms is not None
            and self.maximum_pairing_skew_ms <= MAXIMUM_CAPTURE_PAIRING_SKEW_MS
        )

    @property
    def camera_capture_ready(self) -> bool:
        return self.three_camera_capture_ready or self.four_camera_capture_ready

    def require_three_camera_capture_ready(self) -> None:
        if not self.three_camera_capture_ready:
            raise RuntimeError("HBN topology is not verified for three-camera capture")

    def require_camera_capture_ready(self) -> None:
        if not self.camera_capture_ready:
            raise RuntimeError("HBN topology is not verified for three/four-camera capture")

    def channel_by_role(self) -> dict[str, str]:
        self.require_camera_capture_ready()
        return {
            item.assigned_role: item.port.lower().replace("_", "-")
            for item in self.ports
            if item.assigned_role is not None
        }
