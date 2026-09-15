# Jetson Orin Nano 接收 S100P 指令的修复与联调指导

版本：1.0  
日期：2026-09-10  
对象：Jetson Orin Nano / Ubuntu / ROS 1 Noetic / 现有 `fwd_control` 与轮趣底盘驱动  
S100P 端：J24 UART2，`/dev/ttyS2`，115200 8N1

## 1. 先说明现有问题

`H:\000s100p\0others\rdk_s100_bridge(1).py` 名字虽然叫 RDK bridge，但它实现的是：

```text
TCP server 0.0.0.0:8888 → 解析 V/P/S → 发布 ROS
```

它没有 `serial.Serial(...)`，因此**不会读取 Jetson J12 Pin 8/10**。把 S100P 和 Jetson 的
UART 线接好后，如果 Jetson 仍只运行这个 TCP 脚本，S100P 的 TX 会增长，但 Jetson 不会
收到，也不会向 S100P 回任何字节。

另一个现有实现 `cleaner_coverage_bridge` 已经能在 TCP 上接收 `x,y,yaw` 路径、预览路径，
并通过 `/coverage/start` 人工启动。这部分是正确的 preview-first 路径执行基础，不应被
一个简单串口速度脚本替换。

本次修复原则：

1. 保留 TCP 8888 的覆盖路径桥；
2. 新增一个真正打开 UART 的 Jetson ROS 1 节点；
3. 原文档已有的 `V/P/S`、`x,y,yaw` 和 115200 规则继续兼容；
4. 新增 ACK、NACK、PING/PONG 和 HEARTBEAT，让 S100P 能判断 Jetson 是否在线；
5. 不把自然语言、JSON 或未知内容直接解释为电机指令。

## 2. 已确定的接线

必须在两板断电时连接：

| S100P | Jetson Orin Nano Developer Kit | 说明 |
|---|---|---|
| J24 Pin 8 `UART2_TX` | J12 Pin 10 `UART1_RXD` | S100P 发、Jetson 收 |
| J24 Pin 10 `UART2_RX` | J12 Pin 8 `UART1_TXD` | Jetson 发、S100P 收 |
| J24 Pin 9 `GND` | J12 Pin 9 `GND` | 共地 |

两边均为 3.3 V TTL。不要连接 3.3 V、5 V 或 12 V 电源脚，不使用 RS-232 电平。

S100P 侧已经验证：

```text
/dev/ttyS2
16550A
MMIO 0x394C0000
IRQ 73
UART2=okay
I2C5=disabled
```

## 3. Jetson 先确认 J12 UART1 对应哪个设备

不同 JetPack/BSP 的设备节点可能不同，不能只猜 `/dev/ttyTHS0`。在 Jetson 执行：

```bash
cat /etc/nv_tegra_release
ls -l /dev/ttyTHS* /dev/ttyTCU* 2>/dev/null
dmesg | grep -E 'ttyTHS|3100000.serial'
grep -R '3100000' /proc/device-tree/aliases 2>/dev/null
sudo lsof /dev/ttyTHS0 /dev/ttyTHS1 2>/dev/null
```

通常：

- JetPack 6 官方开发套件常见 J12 UART1 为 `/dev/ttyTHS1`；
- 部分旧 BSP/设备树可能是 `/dev/ttyTHS0`；
- 最终以 `dmesg` 和当前设备树为准。

确认节点后，以下示例以 `/dev/ttyTHS1` 为例。若实际是 `/dev/ttyTHS0`，把命令中的节点
统一替换。

## 4. 解除串口占用

先看谁占用目标节点：

```bash
sudo lsof /dev/ttyTHS1
sudo fuser -v /dev/ttyTHS1
```

如果是 `nvgetty` 或串口登录服务，停止并禁用对应实例：

```bash
sudo systemctl disable --now nvgetty.service 2>/dev/null || true
sudo systemctl disable --now serial-getty@ttyTHS1.service 2>/dev/null || true
```

如果是旧的测试脚本或串口工具，正常结束该进程。不要同时让两个程序打开同一个 UART。

给当前 ROS 用户访问权限：

```bash
sudo usermod -aG dialout "$USER"
```

执行后注销并重新登录一次，或在当前终端临时使用：

```bash
newgrp dialout
```

检查：

```bash
id
ls -l /dev/ttyTHS1
```

## 5. 串口格式：沿用原文档

串口固定为：

```text
波特率：115200
数据位：8
停止位：1
校验：无
流控：无
字符集：ASCII/UTF-8 的 ASCII 子集
消息边界：换行 LF，即 \n
```

### 5.1 速度模式

原格式保持不变：

```text
V,vx,wz\n
```

- `vx`：线速度，单位 m/s，正数前进、负数后退；
- `wz`：角速度，单位 rad/s，正数左转、负数右转；
- 速度模式按原文档要求约 10 Hz 连续发送；
- 1 秒收不到新的有效 `V`，Jetson 发布零 `Twist`。

示例：

```text
V,0.05,0.0
V,0.05,0.0
V,0.05,0.0
```

Jetson 发布：

```text
geometry_msgs/Twist.linear.x  = 0.05
geometry_msgs/Twist.angular.z = 0.0
topic = /cmd_vel
```

### 5.2 停车

原格式保持不变：

```text
S\n
```

Jetson 立即发布全零 `Twist`，并清除活动速度状态。

### 5.3 单个路径点兼容格式

原文档列出的兼容格式：

```text
P,x,y,yaw\n
```

- `x/y`：动捕/地图坐标，单位米；
- `yaw`：弧度；
- 它不能发到 `/cmd_vel`；应进入现有 PositionCommand/coverage 路径接口；
- 旧 `rdk_s100_bridge.py` 对 `P` 只打印警告、没有执行，这是已知未完成项。

第一阶段 UART 点动只启用 `V` 和 `S`；在 PositionCommand 话题、VRPN 坐标系和
`fwd_control` 已确认前，对 `P` 返回 NACK，不假装已执行。

### 5.4 路径序列格式

原覆盖路径文档的正式格式保持不变：

```text
x1,y1,yaw1\n
x2,y2,yaw2\n
x3,y3,yaw3\n
\n
```

空行表示整条路径结束。Jetson 必须收齐、验证所有点后才生成预览，不允许收到第一点就
启动电机。路径进入已有 `cleaner_coverage_bridge`：

```text
路径接收 → /coverage/path_preview → 人工调用 /coverage/start → PositionCommand → fwd_control
```

### 5.5 新增的反向确认格式

以下是旧文档缺失、为可靠联调新增的 Jetson → S100P 消息；不改变旧命令含义：

```text
HELLO,cleaner-jetson-uart,1,ttyTHS1
HEARTBEAT,<monotonic_ms>
PONG,<nonce>
ACK,S
ACK,V,<accepted_vx>,<accepted_wz>
ACK,PATH,<waypoint_count>
NACK,<reason>
EVENT,STOP,deadman_timeout
```

S100P 可发送无运动探针：

```text
PING,trial-1\n
```

Jetson 必须回：

```text
PONG,trial-1\n
```

## 6. Jetson UART 接收程序

项目已经准备了真正的 UART 接收程序：

```text
vision/integrations/jetson_ros1/cleaner_s100p_uart_bridge.py
```

它支持：

- 打开 `/dev/ttyTHS0`、`/dev/ttyTHS1` 或稳定别名 `/dev/cleaner-s100p`；
- 缓存串口碎片并按 `\n` 拆成完整消息；
- 解析 `PING`、`S` 和 `V,vx,wz`；
- 拒绝字段数量错误、NaN、Inf、超限速度和未知类型；
- `S` 发布零 Twist；
- `V` 发布 `/cmd_vel`；
- 1 秒 deadman 自动停车；
- 返回 HELLO、HEARTBEAT、PONG、ACK、NACK；
- 进程退出时发布一次零 Twist。

默认速度范围：

```text
abs(vx) <= 0.25 m/s
abs(wz) <= 0.80 rad/s
```

这只是 UART 桥的输入上限，底盘控制器仍应保留自己的限速和 watchdog。

## 7. 复制到 Jetson

把以下目录复制到 Jetson，例如：

```text
H:\00000shijue\s100p_cleaner_vision\vision\integrations\jetson_ros1
```

目标建议：

```text
/home/wheeltec/worksp_agent/src/cleaner_s100p_uart_bridge/
```

至少包含：

```text
cleaner_s100p_uart_bridge.py
test_cleaner_s100p_uart_protocol.py
README.md
```

在 Jetson 上：

```bash
cd /home/wheeltec/worksp_agent/src/cleaner_s100p_uart_bridge
chmod +x cleaner_s100p_uart_bridge.py
```

## 8. 检查现有依赖，不重装 ROS

```bash
source /opt/ros/noetic/setup.bash
source /home/wheeltec/worksp_agent/devel/setup.bash
python3 -c 'import rospy, serial; from geometry_msgs.msg import Twist; print("dependencies ok")'
```

如果只缺 `serial`，安装系统对应的 Python 3 pyserial 包；不要重装 ROS，不要替换现有
`fwd_control`。例如 Ubuntu 允许时：

```bash
sudo apt-get install python3-serial
```

先运行无 ROS 的解析器测试：

```bash
python3 test_cleaner_s100p_uart_protocol.py
```

应全部通过。

## 9. 启动前确认 ROS 链路

```bash
source /opt/ros/noetic/setup.bash
source /home/wheeltec/worksp_agent/devel/setup.bash
rostopic type /cmd_vel
rostopic info /cmd_vel
rosnode list
```

期望 `/cmd_vel` 类型为：

```text
geometry_msgs/Twist
```

确认轮趣底盘驱动确实订阅 `/cmd_vel`。如果实际 topic 不同，通过脚本 `--topic` 指定，
不要同时发布到多个可能的电机话题。

## 10. 启动 UART 桥

假设已确认 J12 UART1 是 `/dev/ttyTHS1`：

```bash
source /opt/ros/noetic/setup.bash
source /home/wheeltec/worksp_agent/devel/setup.bash
cd /home/wheeltec/worksp_agent/src/cleaner_s100p_uart_bridge
./cleaner_s100p_uart_bridge.py \
  --device /dev/ttyTHS1 \
  --baud 115200 \
  --topic /cmd_vel \
  --deadman 1.0 \
  --max-linear 0.25 \
  --max-angular 0.80 \
  --heartbeat 0.5
```

正常启动后，Jetson 立即：

1. 发布零 Twist；
2. 向 S100P 发送 `HELLO,...`；
3. 每 0.5 秒发送 HEARTBEAT；
4. 开始按行读取 S100P。

## 11. 如何判断 Jetson 真正识别到了信息

在 Jetson 另开终端：

```bash
source /opt/ros/noetic/setup.bash
rostopic echo /cmd_vel
```

S100P 发：

```text
PING,trial-1
```

Jetson 串口应回：

```text
PONG,trial-1
```

S100P 发：

```text
S
```

Jetson 串口应回：

```text
ACK,S
```

`rostopic echo /cmd_vel` 应看到全零 Twist。

S100P 发：

```text
V,0.05,0.0
```

Jetson 串口应回：

```text
ACK,V,0.050000,0.000000
```

`rostopic echo /cmd_vel` 应看到：

```yaml
linear:
  x: 0.05
angular:
  z: 0.0
```

## 12. 分层排错

### 12.1 Jetson 完全收不到

在 Jetson 停止桥接程序后做原始监听：

```bash
stty -F /dev/ttyTHS1 115200 cs8 -cstopb -parenb -crtscts raw -echo
timeout 10 cat /dev/ttyTHS1 | hexdump -C
```

然后让 S100P 只发：

```text
PING,wire-test
S
```

若仍无字节：

1. 检查是否选错 `/dev/ttyTHS*`；
2. 检查 S100P Pin 8 是否接 Jetson Pin 10；
3. 检查两边 Pin 9 是否共地；
4. 检查 J12 Pin 8/10 是否已在 Jetson 设备树中复用为 UART1；
5. 检查是否有其他进程占用 UART。

### 12.2 Jetson 能看到文本，但脚本不识别

确保每条以单个 LF 结束：

```text
正确：56 2c 30 2e 30 35 2c 30 2e 30 0a
含义：V , 0 . 0 5 , 0 . 0 \n
```

不要只发 `\r`，不要发送中文逗号，不要把多条命令粘在一行。

### 12.3 Jetson 回 ACK，但轮子不动

UART 已经正常，排查 ROS/底盘：

```bash
rostopic echo /cmd_vel
rostopic info /cmd_vel
rosnode info /<底盘驱动节点名>
```

再在 Jetson 本机人工发布一次低速 Twist，验证 UART 之外的链路：

```bash
rostopic pub -r 10 /cmd_vel geometry_msgs/Twist \
  '{linear: {x: 0.05, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'
```

结束时按 Ctrl+C，并发布一次零 Twist：

```bash
rostopic pub -1 /cmd_vel geometry_msgs/Twist \
  '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'
```

若 `/cmd_vel` 有消息但底盘不动，问题在底盘驱动、使能状态或它实际订阅的话题，不在 UART。

### 12.4 S100P 收不到 Jetson 回包

S100P TX → Jetson RX 可能已通，但反向线有问题。检查：

```text
Jetson J12 Pin 8 TX → S100P J24 Pin 10 RX
```

Jetson 停止桥接后发送：

```bash
stty -F /dev/ttyTHS1 115200 cs8 -cstopb -parenb -crtscts raw -echo
printf 'JETSON-TX-TEST\n' > /dev/ttyTHS1
```

S100P 的 `/proc/tty/driver/serial` 中 ttyS2 `rx` 应增加。

## 13. 路径模式如何与现有 coverage bridge 合并

不要把一整条路径转成很多 `/cmd_vel` 瞬时值。正确方式是：

1. UART 接收线程按 `x,y,yaw` 收集点；
2. 收到空行后调用与 `decode_waypoints()` 相同的严格校验；
3. 发布 `/coverage/path_preview`；
4. 返回 `ACK,PATH,<count>`；
5. 默认不执行；
6. APP/操作者确认后调用 `/coverage/start`；
7. 现有 bridge 用 VRPN 当前姿态、超时和容差逐点发布 PositionCommand；
8. 收到 `S` 时同时发布零 Twist并调用 `/coverage/cancel`。

现有 TCP coverage bridge 已经实现第 3、5、6、7 项。UART 路径接收最好复用它的
`decode_waypoints()` 和内部路径提交接口，不复制另一套坐标/容差逻辑。

## 14. 与 S100P 视觉/Agent 的最终边界

- APP 网络连接由 Jetson 接收；
- Jetson 把文字、结构化任务、车辆定位和执行状态转给 S100P；
- S100P 负责 SenseVoice、Qwen、垃圾/落叶识别、障碍地图和路线规划；
- S100P 返回高层动作、路径、视觉限速和障碍告警；
- Jetson 最终驱动电机并回传 ACK/执行状态；
- 当前 `V/P/S` 是初期底盘联调格式；正式任务层继续使用已验收的
  `cleaner.lower-command/1.0`，不要把高层 JSON 的任意字段直接变成轮速。

## 15. 最短联调清单

Jetson 负责人依次确认：

- [ ] J12 Pin 8/10 的实际 `/dev/ttyTHS*` 已确认；
- [ ] `nvgetty`/串口终端未占用目标节点；
- [ ] 115200 8N1，无流控；
- [ ] UART 接收脚本正在运行，不是 TCP 8888 旧脚本；
- [ ] S100P 能收到持续 HEARTBEAT；
- [ ] `PING` 返回 `PONG`；
- [ ] `S` 返回 `ACK,S` 且 `/cmd_vel` 为零；
- [ ] `V,0.05,0.0` 返回 ACK 且 `/cmd_vel.linear.x=0.05`；
- [ ] 停发 V 超过 1 秒自动归零；
- [ ] 进程退出时归零；
- [ ] `P` 在尚未接入 PositionCommand 前返回 NACK；
- [ ] 路径必须整条校验、先预览、后 `/coverage/start`。

