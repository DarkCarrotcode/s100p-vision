# Jetson 识别 S100P UART 消息

本目录的 `cleaner_s100p_uart_bridge.py` 在 Jetson Orin Nano 上运行。它打开
J12 Pin 8/10 对应的 UART1，将 S100P 发来的一行 ASCII 消息解析成 ROS 1
`geometry_msgs/Twist`，发布到 `/cmd_vel`，并通过同一 UART 回传 ACK、NACK、心跳。

## 识别规则

| S100P 发来的完整行 | Jetson 行为 | Jetson 回传 |
|---|---|---|
| `PING,test-1` | 只检查链路，不动电机 | `PONG,test-1` |
| `S` | 发布零 `Twist` | `ACK,S` |
| `V,0.05,0.0` | 发布 `linear.x=0.05, angular.z=0` | `ACK,V,0.050000,0.000000` |
| `P,...` | 旧串口桥禁止直接执行路径点 | `NACK,waypoint_not_supported_by_legacy_uart_bridge` |
| 非法、超限、NaN/Inf | 丢弃，不发布原命令 | `NACK,<原因>` |

程序每 0.5 秒发送一次 `HEARTBEAT,<单调毫秒>`。收到有效非零 `V` 后，1 秒内没有
新的有效 `V` 就自动发布零速度，并回传 `EVENT,STOP,deadman_timeout`。

## Jetson 上确认 UART 节点

```bash
cat /etc/nv_tegra_release
dmesg | grep -E 'ttyTHS|3100000.serial'
ls -l /dev/ttyTHS*
sudo lsof /dev/ttyTHS0 /dev/ttyTHS1 2>/dev/null
```

JetPack 6 的官方开发套件通常是 `/dev/ttyTHS1`，其他 BSP 可能是
`/dev/ttyTHS0`。必须以当前 Jetson 的 `dmesg`/设备树为准。关闭占用该节点的
`nvgetty` 或旧桥接进程；不要同时打开同一串口。

## 先测试解析器

```bash
python3 test_cleaner_s100p_uart_protocol.py
```

## 启动桥接

在已经能正常发布 `/cmd_vel` 的 ROS 1 环境中：

```bash
source /opt/ros/noetic/setup.bash
source /home/wheeltec/worksp_agent/devel/setup.bash
python3 cleaner_s100p_uart_bridge.py --device /dev/ttyTHS1
```

如果现场确认节点是 `/dev/ttyTHS0`，将最后一个参数改成对应节点。正常启动后终端应显示：

```text
S100P UART bridge ready: device=/dev/ttyTHS1 baud=115200 topic=/cmd_vel
```

S100P 随即应收到：

```text
HELLO,cleaner-jetson-uart,1,ttyTHS1
HEARTBEAT,...
```

只有 S100P 成功收到 `PONG`、`ACK,S` 和持续心跳后，才进行下一次架空点动。

## 依赖检查

程序使用 ROS Noetic 的 `rospy`、`geometry_msgs` 和 Python `serial`。先检查现有环境：

```bash
python3 -c 'import rospy, serial; from geometry_msgs.msg import Twist; print("dependencies ok")'
```

如果失败，再根据 Jetson 现有 ROS/系统包管理方式补缺失项；不要替换现有 ROS 工作区或
`fwd_control`。串口必须配置为 115200、8N1、无流控。

