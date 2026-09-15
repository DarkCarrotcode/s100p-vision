#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson Orin Nano: receive S100P UART commands and publish ROS1 Twist.

Wire protocol, one ASCII line per message (LF terminated):
    PING[,nonce]       -> PONG[,nonce]
    S                  -> publish zero Twist, reply ACK,S
    V,vx,wz            -> bounded velocity, reply ACK,V,vx,wz

Anything malformed, non-finite or outside the configured envelope is rejected
with NACK and never reaches /cmd_vel.  A deadman timer publishes zero velocity
when valid V messages stop arriving.
"""

from __future__ import print_function

import argparse
import math
import os
import sys
import threading
import time


PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 256
DEFAULT_BAUD = 115200
DEFAULT_DEADMAN_SECONDS = 1.0
DEFAULT_MAX_LINEAR_MPS = 0.25
DEFAULT_MAX_ANGULAR_RPS = 0.80
DEFAULT_HEARTBEAT_SECONDS = 0.5
DEVICE_CANDIDATES = (
    "/dev/cleaner-s100p",
    "/dev/ttyTHS1",  # common on JetPack 6
    "/dev/ttyTHS0",  # used by some older BSP/device-tree mappings
)


class ProtocolError(ValueError):
    pass


def _bounded_float(text, label, maximum_abs):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ProtocolError("%s_not_number" % label)
    if not math.isfinite(value):
        raise ProtocolError("%s_not_finite" % label)
    if abs(value) > maximum_abs:
        raise ProtocolError("%s_out_of_range" % label)
    return value


def parse_line(line, max_linear_mps=DEFAULT_MAX_LINEAR_MPS,
               max_angular_rps=DEFAULT_MAX_ANGULAR_RPS):
    """Return a validated command dict.  This function has no ROS dependency."""
    if not isinstance(line, str):
        raise ProtocolError("line_not_text")
    if not line or len(line.encode("utf-8")) > MAX_LINE_BYTES:
        raise ProtocolError("line_size")
    if "\x00" in line or "\r" in line or "\n" in line:
        raise ProtocolError("embedded_control_character")

    parts = [part.strip() for part in line.split(",")]
    kind = parts[0].upper()
    if kind == "PING":
        if len(parts) > 2 or (len(parts) == 2 and not parts[1]):
            raise ProtocolError("invalid_ping")
        return {"kind": "PING", "nonce": parts[1] if len(parts) == 2 else ""}
    if kind == "S":
        if len(parts) != 1:
            raise ProtocolError("invalid_stop")
        return {"kind": "S", "vx": 0.0, "wz": 0.0}
    if kind == "V":
        if len(parts) != 3:
            raise ProtocolError("invalid_velocity_field_count")
        return {
            "kind": "V",
            "vx": _bounded_float(parts[1], "vx", max_linear_mps),
            "wz": _bounded_float(parts[2], "wz", max_angular_rps),
        }
    if kind == "P":
        raise ProtocolError("waypoint_not_supported_by_legacy_uart_bridge")
    raise ProtocolError("unknown_command")


def choose_device(explicit_device=None):
    if explicit_device:
        if not os.path.exists(explicit_device):
            raise RuntimeError("serial device does not exist: %s" % explicit_device)
        return explicit_device
    for candidate in DEVICE_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    raise RuntimeError(
        "no UART device found; pass --device after checking J12 UART1 mapping"
    )


class JetsonUartBridge(object):
    def __init__(self, serial_port, publisher, twist_type, rospy_module, args):
        self.serial = serial_port
        self.publisher = publisher
        self.Twist = twist_type
        self.rospy = rospy_module
        self.args = args
        self.write_lock = threading.Lock()
        self.last_velocity_monotonic = None
        self.moving_command_active = False
        self.last_heartbeat_monotonic = 0.0
        self.rx_lines = 0
        self.rejected_lines = 0

    def write_line(self, text):
        data = (text + "\n").encode("ascii", "strict")
        with self.write_lock:
            self.serial.write(data)
            self.serial.flush()

    def publish_velocity(self, vx, wz):
        message = self.Twist()
        message.linear.x = vx
        message.angular.z = wz
        self.publisher.publish(message)

    def stop(self, reason, acknowledge=False):
        self.publish_velocity(0.0, 0.0)
        self.moving_command_active = False
        self.last_velocity_monotonic = None
        if acknowledge:
            self.write_line("ACK,S")
        self.rospy.loginfo("[S100P UART] stop reason=%s", reason)

    def handle_line(self, line):
        self.rx_lines += 1
        try:
            command = parse_line(
                line,
                max_linear_mps=self.args.max_linear,
                max_angular_rps=self.args.max_angular,
            )
        except ProtocolError as exc:
            self.rejected_lines += 1
            self.write_line("NACK,%s" % str(exc))
            self.rospy.logwarn("[S100P UART] rejected %r: %s", line, exc)
            return

        kind = command["kind"]
        if kind == "PING":
            suffix = "," + command["nonce"] if command["nonce"] else ""
            self.write_line("PONG%s" % suffix)
            return
        if kind == "S":
            self.stop("remote_stop", acknowledge=True)
            return

        vx = command["vx"]
        wz = command["wz"]
        self.publish_velocity(vx, wz)
        self.last_velocity_monotonic = time.monotonic()
        self.moving_command_active = abs(vx) > 1e-9 or abs(wz) > 1e-9
        self.write_line("ACK,V,%.6f,%.6f" % (vx, wz))
        self.rospy.loginfo(
            "[S100P UART] velocity vx=%.3f m/s wz=%.3f rad/s", vx, wz
        )

    def poll_safety(self):
        now = time.monotonic()
        if (
            self.moving_command_active
            and self.last_velocity_monotonic is not None
            and now - self.last_velocity_monotonic > self.args.deadman
        ):
            self.stop("deadman_timeout")
            self.write_line("EVENT,STOP,deadman_timeout")
        if now - self.last_heartbeat_monotonic >= self.args.heartbeat:
            self.last_heartbeat_monotonic = now
            self.write_line("HEARTBEAT,%d" % int(now * 1000.0))

    def run(self):
        self.stop("bridge_startup")
        self.write_line(
            "HELLO,cleaner-jetson-uart,%d,%s"
            % (PROTOCOL_VERSION, os.path.basename(self.serial.port))
        )
        buffer = bytearray()
        try:
            while not self.rospy.is_shutdown():
                chunk = self.serial.read(64)
                if chunk:
                    buffer.extend(chunk)
                    if len(buffer) > MAX_LINE_BYTES and b"\n" not in buffer:
                        buffer.clear()
                        self.rejected_lines += 1
                        self.write_line("NACK,line_too_long")
                        self.stop("oversized_input")
                    while b"\n" in buffer:
                        raw, _, remainder = buffer.partition(b"\n")
                        buffer[:] = remainder
                        if raw.endswith(b"\r"):
                            raw = raw[:-1]
                        try:
                            line = raw.decode("ascii", "strict").strip()
                        except UnicodeDecodeError:
                            self.rejected_lines += 1
                            self.write_line("NACK,non_ascii")
                            continue
                        if line:
                            self.handle_line(line)
                self.poll_safety()
        finally:
            # Best-effort zero Twist on normal exit, signal, ROS shutdown or error.
            self.stop("bridge_exit")


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Jetson ROS1 bridge for S100P J24 UART2 commands"
    )
    parser.add_argument("--device", help="J12 UART1 device, e.g. /dev/ttyTHS1")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--topic", default="/cmd_vel")
    parser.add_argument("--deadman", type=float, default=DEFAULT_DEADMAN_SECONDS)
    parser.add_argument("--max-linear", type=float, default=DEFAULT_MAX_LINEAR_MPS)
    parser.add_argument("--max-angular", type=float, default=DEFAULT_MAX_ANGULAR_RPS)
    parser.add_argument("--heartbeat", type=float, default=DEFAULT_HEARTBEAT_SECONDS)
    return parser


def main(argv=None):
    args = build_argument_parser().parse_args(argv)
    if args.baud not in (9600, 19200, 38400, 57600, 115200, 921600):
        raise SystemExit("unsupported --baud")
    for value, label in (
        (args.deadman, "deadman"),
        (args.max_linear, "max-linear"),
        (args.max_angular, "max-angular"),
        (args.heartbeat, "heartbeat"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise SystemExit("--%s must be finite and positive" % label)

    try:
        import serial
        import rospy
        from geometry_msgs.msg import Twist
    except ImportError as exc:
        raise SystemExit("missing Jetson runtime dependency: %s" % exc)

    device = choose_device(args.device)
    rospy.init_node("cleaner_s100p_uart_bridge", disable_signals=False)
    publisher = rospy.Publisher(args.topic, Twist, queue_size=10)
    # Give ROS a short opportunity to connect before the startup zero command.
    time.sleep(0.25)
    port = serial.Serial(
        port=device,
        baudrate=args.baud,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.05,
        write_timeout=0.25,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
        exclusive=True,
    )
    rospy.loginfo(
        "S100P UART bridge ready: device=%s baud=%d topic=%s",
        device, args.baud, args.topic,
    )
    try:
        JetsonUartBridge(port, publisher, Twist, rospy, args).run()
    finally:
        port.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

