from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import zlib


MAGIC = 0xA55A
ACK_MAGIC = 0x5AA5
PROTOCOL_VERSION = 1
ACTION_CODES = {"turn": 1, "drive": 2, "set_cleaner": 3, "stop": 4}
ACTION_NAMES = {value: key for key, value in ACTION_CODES.items()}
ACK_STATUS_CODES = {"completed": 0, "failed": 1, "rejected": 2}
ACK_STATUS_NAMES = {value: key for key, value in ACK_STATUS_CODES.items()}
_BODY = struct.Struct("<HBBQIIfffI")
_CRC = struct.Struct("<I")
FRAME_SIZE = _BODY.size + _CRC.size
_ACK_BODY = struct.Struct("<HBBQIBBH")
ACK_FRAME_SIZE = _ACK_BODY.size + _CRC.size


@dataclass(frozen=True)
class McuFrame:
    plan_tag: int
    command_id: int
    action: str
    requires_ack: bool
    cleaning: bool
    preempt: bool
    value0: float
    value1: float
    value2: float
    timeout_ms: int


@dataclass(frozen=True)
class McuAck:
    plan_tag: int
    command_id: int
    action: str
    status: str
    cleaning: bool
    preempt: bool
    error_code: int


def _plan_tag(plan_id: str) -> int:
    try:
        value = int(plan_id, 16)
    except ValueError as error:
        raise ValueError("plan_id must be hexadecimal") from error
    if not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("plan_id is outside the uint64 wire range")
    return value


def encode_command(plan_id: str, command: dict) -> bytes | None:
    """Encode one hardware command; software-only checkpoints return None."""
    action = str(command.get("action", ""))
    if action == "target_reached":
        return None
    if action not in ACTION_CODES:
        raise ValueError(f"Unsupported MCU action: {action}")
    command_id = int(command["id"])
    if command_id < 0:
        raise ValueError("command id must be non-negative")
    timeout_ms = round(float(command.get("timeout_s", 0.0)) * 1000.0)
    if not 0 <= timeout_ms <= 0xFFFFFFFF:
        raise ValueError("timeout is outside uint32 range")
    flags = int(bool(command.get("requires_ack", True)))
    preempt = bool(command.get("preempt", False))
    if preempt and action != "stop":
        raise ValueError("Only stop may carry the preempt flag")
    if bool(command.get("cleaning", False)) and action != "drive":
        raise ValueError("Only drive may carry the cleaning flag")
    if preempt:
        flags |= 1 << 2
    value0 = value1 = value2 = 0.0
    if action == "turn":
        value0 = float(command["angle_deg"])
        value1 = float(command["angular_speed_deg_s"])
    elif action == "drive":
        value0 = float(command["distance_m"])
        value1 = float(command["speed_mps"])
        if bool(command.get("cleaning", False)):
            flags |= 1 << 1
    elif action == "set_cleaner":
        value0 = 1.0 if bool(command["enabled"]) else 0.0
    body = _BODY.pack(
        MAGIC, PROTOCOL_VERSION, ACTION_CODES[action], _plan_tag(plan_id),
        command_id, flags, value0, value1, value2, timeout_ms,
    )
    return body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)


def decode_frame(frame: bytes) -> McuFrame:
    if len(frame) != FRAME_SIZE:
        raise ValueError(f"Expected {FRAME_SIZE} bytes, got {len(frame)}")
    body, supplied_crc = frame[:-_CRC.size], _CRC.unpack(frame[-_CRC.size:])[0]
    expected_crc = zlib.crc32(body) & 0xFFFFFFFF
    if supplied_crc != expected_crc:
        raise ValueError("CRC32 mismatch")
    magic, version, action_code, plan_tag, command_id, flags, value0, value1, value2, timeout_ms = _BODY.unpack(body)
    if magic != MAGIC or version != PROTOCOL_VERSION:
        raise ValueError("Unsupported MCU frame header")
    if action_code not in ACTION_NAMES:
        raise ValueError(f"Unknown action code: {action_code}")
    if flags & ~0x7:
        raise ValueError("MCU frame contains unknown flag bits")
    if flags & (1 << 2) and ACTION_NAMES[action_code] != "stop":
        raise ValueError("Only stop may carry the preempt flag")
    if flags & (1 << 1) and ACTION_NAMES[action_code] != "drive":
        raise ValueError("Only drive may carry the cleaning flag")
    return McuFrame(
        plan_tag=plan_tag,
        command_id=command_id,
        action=ACTION_NAMES[action_code],
        requires_ack=bool(flags & 1),
        cleaning=bool(flags & (1 << 1)),
        preempt=bool(flags & (1 << 2)),
        value0=value0,
        value1=value1,
        value2=value2,
        timeout_ms=timeout_ms,
    )


def encode_ack(
    plan_id: str,
    command_id: int,
    action: str,
    *,
    status: str = "completed",
    cleaning: bool = False,
    preempt: bool = False,
    error_code: int = 0,
) -> bytes:
    """Encode an MCU-to-host completion acknowledgement with its own magic."""
    if action not in ACTION_CODES:
        raise ValueError(f"Unsupported MCU ACK action: {action}")
    if status not in ACK_STATUS_CODES:
        raise ValueError(f"Unsupported MCU ACK status: {status}")
    if command_id < 0 or command_id > 0xFFFFFFFF:
        raise ValueError("ACK command id is outside uint32 range")
    if error_code < 0 or error_code > 0xFFFF:
        raise ValueError("ACK error code is outside uint16 range")
    if cleaning and action != "drive":
        raise ValueError("Only drive ACK may carry the cleaning flag")
    if preempt and action != "stop":
        raise ValueError("Only stop ACK may carry the preempt flag")
    if status == "completed" and error_code != 0:
        raise ValueError("A completed ACK must have error_code=0")
    if status != "completed" and error_code == 0:
        raise ValueError("A failed or rejected ACK must carry a nonzero error code")
    flags = int(bool(cleaning)) | (int(bool(preempt)) << 1)
    body = _ACK_BODY.pack(
        ACK_MAGIC,
        PROTOCOL_VERSION,
        ACK_STATUS_CODES[status],
        _plan_tag(plan_id),
        int(command_id),
        ACTION_CODES[action],
        flags,
        int(error_code),
    )
    return body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)


def decode_ack(frame: bytes) -> McuAck:
    if len(frame) != ACK_FRAME_SIZE:
        raise ValueError(f"Expected {ACK_FRAME_SIZE} ACK bytes, got {len(frame)}")
    body, supplied_crc = frame[:-_CRC.size], _CRC.unpack(frame[-_CRC.size:])[0]
    if supplied_crc != (zlib.crc32(body) & 0xFFFFFFFF):
        raise ValueError("ACK CRC32 mismatch")
    magic, version, status_code, plan_tag, command_id, action_code, flags, error_code = (
        _ACK_BODY.unpack(body)
    )
    if magic != ACK_MAGIC or version != PROTOCOL_VERSION:
        raise ValueError("Unsupported MCU ACK frame header")
    if status_code not in ACK_STATUS_NAMES:
        raise ValueError(f"Unknown ACK status code: {status_code}")
    if action_code not in ACTION_NAMES:
        raise ValueError(f"Unknown ACK action code: {action_code}")
    if flags & ~0x3:
        raise ValueError("ACK contains unknown flag bits")
    action = ACTION_NAMES[action_code]
    cleaning = bool(flags & 1)
    preempt = bool(flags & 2)
    status = ACK_STATUS_NAMES[status_code]
    if cleaning and action != "drive":
        raise ValueError("Only drive ACK may carry the cleaning flag")
    if preempt and action != "stop":
        raise ValueError("Only stop ACK may carry the preempt flag")
    if (status == "completed") != (error_code == 0):
        raise ValueError("ACK status and error code are inconsistent")
    return McuAck(
        plan_tag=plan_tag,
        command_id=command_id,
        action=action,
        status=status,
        cleaning=cleaning,
        preempt=preempt,
        error_code=error_code,
    )


class McuExecutionTracker:
    """Validate a complete normal-plan ACK stream in strict hardware order."""

    def __init__(self, plan: dict):
        if plan.get("protocol_version") != "sanitation-mcu/1":
            raise ValueError("Only sanitation-mcu/1 plans can be tracked")
        if plan.get("plan_identity_schema") == "sanitation-plan-identity/2":
            from .planning import RoutePlan

            RoutePlan.from_dict(plan).verify_plan_id()
        self.plan_id = str(plan.get("plan_id", ""))
        self.plan_tag = _plan_tag(self.plan_id)
        commands = list(plan.get("commands", []))
        self.hardware_commands = [
            command for command in commands if command.get("action") != "target_reached"
        ]
        if any(command.get("requires_ack") is not True for command in self.hardware_commands):
            raise ValueError("every hardware command must explicitly require an ACK")
        ids = [int(command["id"]) for command in commands]
        if ids != sorted(set(ids)):
            raise ValueError("plan command ids must be unique and increasing")
        self.checkpoints_by_command: dict[int, list[int]] = {}
        for checkpoint in commands:
            if checkpoint.get("action") != "target_reached":
                continue
            if checkpoint.get("commit_eligible") is not True:
                continue
            ack_after = checkpoint.get("ack_after_command_id")
            if not isinstance(ack_after, int) or ack_after < 0:
                raise ValueError("target checkpoint lacks ack_after_command_id")
            hardware = next(
                (
                    command for command in self.hardware_commands
                    if int(command["id"]) == ack_after
                ),
                None,
            )
            if (
                hardware is None
                or hardware.get("action") != "drive"
                or hardware.get("cleaning") is not True
                or checkpoint.get("ack_after_action") != "drive"
            ):
                raise ValueError(
                    "target checkpoint is not bound to a cleaning drive command"
                )
            self.checkpoints_by_command.setdefault(ack_after, []).append(
                int(checkpoint["target_id"])
            )
        self.index = 0
        self.authorized_target_ids: list[int] = []

    def accept(self, ack: McuAck) -> list[int]:
        if ack.plan_tag != self.plan_tag:
            raise ValueError("ACK belongs to another plan")
        if self.index >= len(self.hardware_commands):
            raise ValueError("ACK stream contains a duplicate or extra completion")
        expected = self.hardware_commands[self.index]
        expected_id = int(expected["id"])
        if ack.command_id != expected_id:
            raise ValueError(
                f"ACK is duplicate or out of order: got {ack.command_id}, expected {expected_id}"
            )
        if ack.action != expected.get("action"):
            raise ValueError("ACK action does not match the planned command")
        expected_cleaning = bool(expected.get("cleaning", False))
        if ack.cleaning != expected_cleaning:
            raise ValueError("ACK cleaning state does not match the planned drive")
        if ack.preempt != bool(expected.get("preempt", False)):
            raise ValueError("ACK preempt state does not match the planned command")
        if ack.status != "completed":
            raise RuntimeError(
                f"MCU command {ack.command_id} did not complete: "
                f"{ack.status}, error_code={ack.error_code}"
            )
        self.index += 1
        targets = list(self.checkpoints_by_command.get(ack.command_id, []))
        self.authorized_target_ids.extend(targets)
        return targets


def validate_ack_log(plan: dict, payload: bytes) -> tuple[list[McuAck], list[int]]:
    if not payload or len(payload) % ACK_FRAME_SIZE:
        raise ValueError(
            f"ACK log must contain one or more complete {ACK_FRAME_SIZE}-byte frames"
        )
    tracker = McuExecutionTracker(plan)
    acknowledgements: list[McuAck] = []
    for offset in range(0, len(payload), ACK_FRAME_SIZE):
        ack = decode_ack(payload[offset : offset + ACK_FRAME_SIZE])
        tracker.accept(ack)
        acknowledgements.append(ack)
    return acknowledgements, list(dict.fromkeys(tracker.authorized_target_ids))


def encode_preempt_stop(plan_id: str, command_id: int = 0, timeout_s: float = 1.0) -> bytes:
    """Build an out-of-band stop that must bypass normal plan/id ordering."""
    frame = encode_command(
        plan_id,
        {
            "id": command_id,
            "action": "stop",
            "requires_ack": True,
            "preempt": True,
            "timeout_s": timeout_s,
        },
    )
    assert frame is not None
    return frame


def export_plan(plan: dict, output_path: str | Path) -> dict:
    if plan.get("protocol_version") != "sanitation-mcu/1":
        raise ValueError("Only sanitation-mcu/1 plans can be exported")
    if plan.get("plan_identity_schema") == "sanitation-plan-identity/2":
        from .planning import RoutePlan

        RoutePlan.from_dict(plan).verify_plan_id()
    commands = list(plan.get("commands", []))
    ids = [int(command["id"]) for command in commands]
    if ids != sorted(set(ids)):
        raise ValueError("command ids must be unique and increasing")
    encoded = [frame for command in commands if (frame := encode_command(plan["plan_id"], command)) is not None]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"".join(encoded))
    manifest = {
        "protocol_version": plan["protocol_version"],
        "plan_id": plan["plan_id"],
        "frame_size_bytes": FRAME_SIZE,
        "ack_protocol": "sanitation-mcu-ack/1",
        "ack_frame_size_bytes": ACK_FRAME_SIZE,
        "hardware_frame_count": len(encoded),
        "software_checkpoint_count": len(commands) - len(encoded),
        "binary_file": str(output.resolve()),
        "binary_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "binary_size_bytes": output.stat().st_size,
        "crc": "CRC-32/ISO-HDLC over the first 36 bytes of each frame",
        "endianness": "little",
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
