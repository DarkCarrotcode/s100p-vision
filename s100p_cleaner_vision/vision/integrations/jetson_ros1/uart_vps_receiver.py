#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson UART V/P/S 文本协议接收器(初期底盘联调)。

按《JETSON_UART_RECEIVER_REPAIR_GUIDE》实现:
  - 独占打开 /dev/ttyTHS0(或 --port 指定),115200 8N1
  - 缓存串口碎片,按 \\n 拆成完整消息
  - 解析 PING / S / V,vx,wz / P,x,y,yaw
  - 校验字段数、NaN/Inf、限速、未知类型
  - S → 发布零 Twist;V → 发布 /cmd_vel;P → 现阶段 NACK
  - 1 秒 deadman 自动停车
  - 回包:HELLO / HEARTBEAT / PONG / ACK / NACK / EVENT
  - 启动和退出各发布一次零 Twist

运行:
  source ~/wheeltec_robot/devel/setup.bash
  export ROS_MASTER_URI=http://localhost:11311
  export ROS_HOSTNAME=localhost
  python3 uart_vps_receiver.py _port:=/dev/ttyTHS0
"""

from __future__ import annotations

import math
import threading
import time

import rospy
import serial
from geometry_msgs.msg import Twist


class VPSReceiver:
    def __init__(self) -> None:
        rospy.init_node("cleaner_s100p_uart_bridge", anonymous=False)

        port = rospy.get_param("~port", "/dev/ttyTHS0")
        baud = rospy.get_param("~baud", 115200)
        topic = rospy.get_param("~topic", "/cmd_vel")
        self.max_linear = float(rospy.get_param("~max_linear", 0.25))
        self.max_angular = float(rospy.get_param("~max_angular", 0.80))
        self.deadman = float(rospy.get_param("~deadman", 1.0))
        self.hb_period = float(rospy.get_param("~heartbeat_period", 0.5))

        # 所有 cleaner UART 工具都必须使用 exclusive=True。它使用 Linux
        # advisory lock，防止文本协议与 CLNR/原始监视器竞争读取同一串口。
        self.ser = serial.Serial(
            port,
            baud,
            timeout=0.1,
            write_timeout=0.5,
            exclusive=True,
        )
        self.cmd_vel_pub = rospy.Publisher(topic, Twist, queue_size=1)

        self._buf = bytearray()
        self._last_v_time = 0.0
        self._running = True
        self._tx_lock = threading.Lock()

        # 启动:发 HELLO + 发布零 Twist
        self._send_line("HELLO,cleaner-jetson-uart,1,%s" % port.split("/")[-1])
        self._pub_twist(0.0, 0.0)
        rospy.loginfo("UART V/P/S 接收器启动: %s @ %d, 输出 %s", port, baud, topic)

        self._reader = threading.Thread(target=self._read_loop, name="vps-reader", daemon=True)
        self._reader.start()

        self._hb_timer = rospy.Timer(rospy.Duration(self.hb_period), self._hb_cb)
        self._deadman_timer = rospy.Timer(rospy.Duration(0.1), self._deadman_cb)

    # ---------- 发送 ----------
    def _send_line(self, line: str) -> None:
        try:
            with self._tx_lock:
                self.ser.write((line + "\n").encode("ascii"))
                self.ser.flush()
        except (serial.SerialException, OSError) as exc:
            rospy.logwarn("串口写失败: %s", exc)

    def _pub_twist(self, vx: float, wz: float) -> None:
        twist = Twist()
        twist.linear.x = vx
        twist.angular.z = wz
        self.cmd_vel_pub.publish(twist)

    # ---------- 接收 ----------
    def _read_loop(self) -> None:
        while self._running and not rospy.is_shutdown():
            try:
                chunk = self.ser.read(256)
            except serial.SerialException as exc:
                rospy.logwarn("串口读失败: %s", exc)
                time.sleep(0.2)
                continue
            if not chunk:
                continue
            self._buf.extend(chunk)
            while b"\n" in self._buf:
                raw, self._buf = self._buf.split(b"\n", 1)
                line = raw.strip()
                if line:
                    text = line.decode("ascii", "ignore").strip()
                    rospy.loginfo("UART RX: %s", text)
                    try:
                        self._handle_line(text)
                    except Exception as exc:
                        # 单条坏消息不能终止串口 reader；同时给 S100P 一个
                        # 明确失败响应，避免静默超时。
                        rospy.logerr("处理 UART 消息失败 line=%r: %s", text, exc)
                        self._send_line("NACK,internal_error")

    def _handle_line(self, line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if not parts:
            return
        cmd = parts[0].upper()

        if cmd == "PING":
            if len(parts) != 2 or not parts[1]:
                self._send_line("NACK,bad_fields")
                return
            nonce = parts[1]
            self._send_line("PONG,%s" % nonce)
            rospy.loginfo("PING -> PONG(%s)", nonce)

        elif cmd == "S":
            self._pub_twist(0.0, 0.0)
            self._last_v_time = 0.0  # 清除活动速度状态
            self._send_line("ACK,S")
            rospy.loginfo("S -> 停车")

        elif cmd == "V":
            if len(parts) != 3:
                self._send_line("NACK,bad_fields")
                return
            try:
                vx = float(parts[1])
                wz = float(parts[2])
            except ValueError:
                self._send_line("NACK,bad_fields")
                return
            if not (math.isfinite(vx) and math.isfinite(wz)):
                self._send_line("NACK,non_finite")
                return
            if abs(vx) > self.max_linear or abs(wz) > self.max_angular:
                self._send_line("NACK,overspeed")
                rospy.logwarn("V 超速被拒: vx=%.3f wz=%.3f", vx, wz)
                return
            self._pub_twist(vx, wz)
            self._last_v_time = time.time()
            self._send_line("ACK,V,%.6f,%.6f" % (vx, wz))
            rospy.loginfo("V -> vx=%.3f wz=%.3f", vx, wz)

        elif cmd == "P":
            # 路径点:第一阶段未接入 PositionCommand,不假装执行
            self._send_line("NACK,path_not_supported")

        else:
            self._send_line("NACK,unknown_type")

    # ---------- 心跳 / deadman ----------
    def _hb_cb(self, _event) -> None:
        self._send_line("HEARTBEAT,%d" % int(time.time() * 1000))

    def _deadman_cb(self, _event) -> None:
        if self._last_v_time > 0 and (time.time() - self._last_v_time) > self.deadman:
            self._pub_twist(0.0, 0.0)
            self._last_v_time = 0.0
            self._send_line("EVENT,STOP,deadman_timeout")
            rospy.logwarn("deadman 超时(%.1fs 无 V),自动停车", self.deadman)

    def shutdown(self) -> None:
        self._running = False
        self._hb_timer.shutdown()
        self._deadman_timer.shutdown()
        self._pub_twist(0.0, 0.0)
        if self._reader.is_alive():
            self._reader.join(timeout=0.5)
        try:
            with self._tx_lock:
                if self.ser.is_open:
                    self.ser.flush()
                    self.ser.close()
        except (serial.SerialException, OSError) as exc:
            rospy.logwarn("关闭串口失败: %s", exc)


def main() -> None:
    recv = None
    try:
        recv = VPSReceiver()
        rospy.on_shutdown(recv.shutdown)
        rospy.spin()
    except serial.SerialException as exc:
        rospy.logfatal("无法打开串口: %s", exc)


if __name__ == "__main__":
    main()
