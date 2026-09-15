# S100P 与 Jetson Orin Nano 无人清扫车对接报告

版本：1.0（Jetson 侧实施稿）  
日期：2026-09-10  
适用硬件：RDK S100P + NVIDIA Jetson Orin Nano Developer Kit 参考载板  
传输用途：APP 任务输入、车辆状态、视觉/规划结果和高层运动指令；**不传视频，不传 PWM，不替代硬急停**

## 1. 结论

系统采用以下职责划分：

- **RDK S100P 是视觉与语义处理单元**：接入四路车载摄像头，完成垃圾/落叶识别、障碍物标记、平面地图融合、清扫路线规划，并复用已验收的 SenseVoice、Qwen、APP API、Agent 和 `cleaner.lower-command/1.0` 高层动作协议。
- **Jetson Orin Nano 是上位机和车辆执行单元**：接收 APP 网络连接，维护车辆定位/里程计和 ROS 1 控制节点，把 APP 的文字或结构化任务转交 S100P；收到 S100P 返回的高层任务、路线和速度上限后，经过安全校验再驱动电机。
- 两板之间使用 **3.3 V TTL 硬件 UART、三线全双工连接**。不得使用普通 GPIO 高低电平脉冲表达速度或任务，也不得连接 RS-232 电平。
- 串口固定为 **115200 baud、8 数据位、1 停止位、无校验、无硬件流控（115200 8N1）**。它足以传稀疏障碍物、路线、命令和状态；图像、点云及完整高分辨率栅格地图不得走此串口。

当前状态必须如实理解：物理针脚和目标架构已经确定，但板间消息桥尚未作为现成功能验收。S100P 当前 `/dev/ttyS2` 在内核中仍显示 `uart:unknown`，说明 UART2 的设备树/管脚复用尚未生效；接线后仍需按第 8 节完成启用和回环验收。

## 2. 确定的物理管脚

### 2.1 三根信号线

| 方向 | RDK S100P 主扩展排针 | Jetson Orin Nano 开发套件排针 | 接法 |
|---|---|---|---|
| S100P → Jetson | **J24 物理 Pin 8，UART2_TX，3.3 V** | **J12 物理 Pin 10，UART1_RXD，3.3 V** | 交叉连接 |
| Jetson → S100P | **J24 物理 Pin 10，UART2_RX，3.3 V** | **J12 物理 Pin 8，UART1_TXD，3.3 V** | 交叉连接 |
| 信号参考地 | **J24 物理 Pin 9，GND** | **J12 物理 Pin 9，GND** | 直连共地 |

接线图：

```text
RDK S100P J24                         Jetson Orin Nano J12

Pin 8   UART2_TX_3V3  --------------> Pin 10  UART1_RXD
Pin 10  UART2_RX_3V3  <-------------- Pin 8   UART1_TXD
Pin 9   GND            --------------- Pin 9   GND
```

### 2.2 接线硬约束

1. **先断开两块板的电源，再接或拔杜邦线。**
2. 以两块 PCB 上的 Pin 1 三角标识和丝印为准确认方向，不根据照片左右方向猜测。
3. 两边信号均为 3.3 V TTL，可直接连接；不使用 MAX232，不接 5 V UART，不接 12 V。
4. **不得连接两块板的 3.3 V 或 5 V 供电脚。** 两板独立供电，只连接 TX、RX、GND，避免倒灌。
5. 线长建议不超过 30 cm。进入整车后若线束较长、邻近电机或继电器，改用两端 3.3 V UART↔隔离式 RS-485/CAN 收发器；TTL 不适合作为长距离车内总线。
6. 本串口不取代独立硬接线急停、碰撞/跌落传感器、驱动器使能线和底盘 watchdog。

## 3. 两侧串口设备

### 3.1 S100P

- 目标硬件：Acore `UART2`，J24 Pin 8/10。
- 目标 Linux 节点：`/dev/ttyS2`。
- 禁止使用：`/dev/ttyS0`，它是 S100P 系统调试控制台，当前内核命令行含 `console=ttyS0,921600n8`。
- 禁止使用：`/dev/ttyS1`，本机检查时由 Cypress 蓝牙固件下载进程占用。
- 2026-09-10 实机检查结果：`ttyS2` 存在但 `/proc/tty/driver/serial` 报告 `uart:unknown`，尚不具备真实收发能力。

S100P 的 J24 Pin 8/10 与 I2C5 复用。使用 UART2 前需要：

1. 完全断电；
2. 把 `SW6` 中标为 **40 PIN** 的拨码置于 **0 / UART2** 档；
3. 在设备树中禁用 `i2c5`、启用 `uart2`；
4. 安装生成的 DTB，并在有回滚方法的前提下重启一次；
5. 确认 `/proc/tty/driver/serial` 中 ttyS2 为真实 UART，而不是 `unknown`。

设备树目标状态：

```dts
&i2c5 {
    status = "disabled";
};

&uart2 {
    status = "okay";
};
```

设备树修改必须针对当前 RDK OS 4.0.5 的实际 BSP/DTB 完成，不能把其他版本的 DTB 直接覆盖到板上。

### 3.2 Jetson Orin Nano

- 目标硬件：开发套件参考载板 `J12 UART1`，Pin 8/10。
- 固定物理方向：Pin 8 是 `UART1_TXD`，Pin 10 是 `UART1_RXD`。
- Linux 设备节点**不得只按名称猜测**：JetPack 6 的官方支持答复曾将 J12 Pin 8/10 映射为 `/dev/ttyTHS1`；其他 BSP/JetPack 配置中可能映射为 `/dev/ttyTHS0`。现有车辆环境使用 ROS 1 Noetic，更应以本机设备树和启动日志为准。

Jetson 开发人员先执行：

```bash
cat /etc/nv_tegra_release
ls -l /dev/ttyTHS* /dev/ttyTCU* 2>/dev/null
grep -E '3100000|serial|ttyTHS' /proc/device-tree/aliases/* 2>/dev/null
dmesg | grep -E 'ttyTHS|3100000.serial'
sudo lsof /dev/ttyTHS0 /dev/ttyTHS1 2>/dev/null
```

若设备节点没有出现或 Pin 8/10 仍被配置为 GPIO，使用与当前 JetPack 配套的 Jetson-IO/设备树配置启用 J12 UART1，然后重启 Jetson。不要占用 Jetson 的调试 UART，也不要同时让 `nvgetty` 与桥接进程打开同一个节点。

建议创建稳定别名 `/dev/cleaner-s100p`，由 udev 规则或部署脚本把它指向现场确认的 `/dev/ttyTHS0` 或 `/dev/ttyTHS1`；业务服务只使用该稳定别名。

## 4. 四路摄像头和 S100P 视觉职责

四路相机的物理角色冻结如下：

| 扩展板端口 | 零件编号 | 车辆角色 | 当前可声明状态 |
|---|---|---|---|
| `J2100_A` | `704001945AA` | 正前 `front` | 用户确认端口/角色；A 口曾测得 GMSL2 锁和 MAX96717F，仍未获得稳定视频流 |
| `J2100_B` | `702000865AA` | 左前 `front_left` | 用户授权逻辑分配；Sensor/profile/VC/实流待验证 |
| `J2100_C` | `702000865AA` | 右前 `front_right` | 用户授权逻辑分配；Sensor/profile/VC/实流待验证 |
| `J2100_D` | `704001942AA` | 车尾 `rear` | 用户确认端口/角色；Sensor/profile/VC/实流待验证 |

不能因为零件号相近，就把 942AA 的 Sensor、串行器、`extra_mode`、RAW/YUV 格式或 VC 写成已确认值。每路必须分别完成 GMSL 锁、Sensor/ISP 身份、供应商配置、稳定出流、畸变标定和车体外参后，才允许进入真实四路融合。

S100P 的视觉输出按以下层级发送给 Jetson：

- `obstacle.alert`：近场硬障碍、动态障碍、建议立即停车或限速；最高优先级。
- `speed.limit`：视觉给出的速度上限和有效期，不直接给轮速。
- `map.obstacle_delta`：车体/地图坐标下的稀疏障碍物多边形、置信度、来源相机、时间戳和地图修订号。
- `route.preview`：路线 ID、路线哈希、地图修订号、航点/控制原语预览。
- `lower.command`：复用 `cleaner.lower-command/1.0`，只包含白名单高层动作，例如 `follow_route / 0x0103`、`clean_point / 0x0102`、暂停、取消、回充和急停。

Jetson 不应接收或依赖四路原始画面；原始帧和推理留在 S100P，减少带宽与 Jetson 负载。

## 5. APP、S100P 与 Jetson 的数据流

```text
APP
 │  Wi-Fi/以太网：文本、结构化任务、确认、急停、状态查询
 ▼
Jetson Orin Nano（上位机、ROS 1、定位、路径执行、电机驱动）
 │
 │ UART：带长度、序号、CRC32、ACK、有效期的双向帧
 ▼
RDK S100P（SenseVoice + Qwen + cleaner-ai + cleaner-vision）
 │
 ├─ 垃圾/落叶检测与标注
 ├─ 障碍物融合与平面地图
 ├─ 清扫路线规划
 └─ cleaner.lower-command/1.0 高层动作
```

### 5.1 Jetson → S100P

- `app.text_command`：APP 发来的自然语言文字，默认 `execute=false`、`confirmed=false`。
- `app.structured_command`：APP 已生成的结构化白名单任务；仍由 S100P 现有验证器复核。
- `app.confirm`：用户对相同 `request_id` 的显式确认。
- `safety.stop`：软件急停，绕过 Qwen，映射到 `emergency_stop / 0x0001`。
- `vehicle.state`：Jetson 定位、速度、横摆角速度、控制模式、急停状态及单调时间戳。
- `execution.status`：对 S100P 高层命令的 `accepted/running/succeeded/failed/cancelled` 状态。
- `heartbeat`：100–200 ms 周期链路心跳。

### 5.2 S100P → Jetson

- `app.response`：S100P APP API/Agent 的规范化答复与预览。
- `lower.command`：已通过白名单、CRC、确认策略和有效期生成的高层动作。
- `route.preview` / `route.commit`：路线预览与经确认后的路线提交。
- `obstacle.alert` / `map.obstacle_delta` / `speed.limit`：视觉安全和地图增量。
- `health` / `heartbeat`：模型、相机、视觉进程和串口链路状态。

### 5.3 手动摇杆例外

APP 的实时摇杆速度流由 Jetson 直接处理，不调用 Qwen，也不走可靠任务队列。该通道必须有 `lease_id`、单调序号、`ttl_ms <= 150` 和 deadman；Jetson 200–300 ms 未收到新帧就把目标速度归零。S100P 可返回视觉速度上限或急停覆盖，但不生成高频轮速。

## 6. UART 帧和消息约定

旧的纯文本 `V,vx,wz`、`P,x,y,yaw`、`S` 协议只适合早期实验，不足以承担双向 APP/视觉/任务链路。正式联调采用带边界和校验的帧：

```text
magic[4] = "CLNR"
version[1] = 0x01
payload_length[4] = uint32 big-endian，最大 4096
payload[payload_length] = UTF-8 JSON
crc32[4] = 对 version + payload_length + payload 计算
```

JSON 公共字段：

```json
{
  "protocol": "cleaner.interboard/1.0",
  "sender": "jetson",
  "kind": "app.text_command",
  "sequence": 1024,
  "request_id": "UUID-or-stable-id",
  "sent_at_ms": 1788960000123,
  "ttl_ms": 5000,
  "payload": {}
}
```

强制规则：

1. 每个发送方向维护独立、单调递增的 `sequence`。
2. 命令以 `request_id` 幂等；重发同一请求必须返回同一 ACK/结果，不能重复执行。
3. 接收方验证 magic、版本、长度、CRC32、字段类型、白名单和有效期后才 ACK。
4. 普通任务默认 5 s 过期；软件急停 500 ms 过期；过期命令只返回 NACK。
5. `execute=true` 的运动任务必须同时满足 `confirmed=true`。预览消息永远不能驱动车辆。
6. 串口断开、CRC 连续失败或心跳超时后，Jetson 必须停止发新运动目标并让底盘进入安全停止。
7. 视觉 `obstacle.alert` 可以降低速度上限或触发安全停止，但任何普通视觉检测不得绕过 Jetson/底盘安全状态机。

## 7. Jetson 端落地要求

现有 Jetson 工作区为 `/home/wheeltec/worksp_agent`，ROS 1 Noetic 控制节点和 `fwd_control` 继续保留。新增一个独立进程/ROS 包，例如 `cleaner_s100p_uart_bridge`，职责限定为：

1. 独占 `/dev/cleaner-s100p`；禁止与串口终端、`nvgetty` 或其他脚本并发打开。
2. 接收 APP 请求后生成 `cleaner.interboard/1.0` 帧并转发 S100P。
3. 验证 S100P 返回帧、CRC、有效期、请求去重和动作白名单。
4. 把 `route.preview` 发布为仅可视化 topic；只有 `route.commit` 或 `lower.command` 且 `preview=false` 才可进入执行状态机。
5. 把 `follow_route / 0x0103` 映射到已有覆盖路径桥的 start/cancel/reset 服务，不把参数解释为任意脚本或 PWM。
6. 发布稀疏障碍物和速度上限给本地规划/安全层；速度上限过期后采用更保守的默认值。
7. 向 S100P 回传定位、速度、执行状态和错误码。
8. 心跳丢失时停止；恢复连接后不得自动续跑旧路线，必须重新校验 `route_id + route_hash + map_revision` 并获得确认。

建议 ROS 接口：

```text
/cleaner/s100p/health                 std_msgs/String 或诊断消息
/cleaner/s100p/obstacles              自定义稀疏障碍消息
/cleaner/s100p/speed_limit            自定义带 ttl 的限速消息
/cleaner/s100p/route_preview          nav_msgs/Path（仅预览）
/cleaner/s100p/command_status         自定义任务状态
/cleaner/vehicle_state_to_s100p       自定义车辆状态
/cleaner/s100p/start_route            服务；必须绑定 route_id/hash/revision
/cleaner/s100p/cancel                 服务
```

## 8. 启用和验收顺序

### 8.1 上电前

1. 两板关机并拔掉电源。
2. S100P `SW6 / 40 PIN` 拨到 `0 / UART2`。
3. 按第 2 节只接三根线，复核 TX/RX 交叉和 GND。
4. 两板独立供电；先保证两板单独均可正常启动。

### 8.2 S100P 启用后检查

```bash
cat /proc/cmdline
cat /proc/tty/driver/serial
ls -l /dev/ttyS2
sudo lsof /dev/ttyS2 2>/dev/null
```

通过标准：

- `/proc/cmdline` 没有 `console=ttyS2`；
- ttyS2 显示真实 UART 地址/IRQ，不是 `uart:unknown`；
- 没有其他进程占用 ttyS2。

### 8.3 Jetson 检查

```bash
cat /etc/nv_tegra_release
dmesg | grep -E 'ttyTHS|3100000.serial'
ls -l /dev/ttyTHS*
sudo lsof /dev/ttyTHS0 /dev/ttyTHS1 2>/dev/null
```

确认 J12 Pin 8/10 对应的节点后再建立 `/dev/cleaner-s100p`，并把桥接服务用户加入 `dialout` 组。

### 8.4 分级联调

1. **单板回环**：分别短接每块板的 TX/RX，115200 下发送随机数据，CRC/字节必须完全一致。
2. **双板无运动 ping**：恢复交叉接线，只发送 `hello/heartbeat/ack`，连续 10 分钟无 CRC 错误和断连。
3. **APP 只读**：Jetson 发送 health/actions/query_status，S100P 返回结果；所有请求 `execute=false`。
4. **语义预览**：发送文字任务，检查 S100P 返回 `lower_controller_command.preview=true`，Jetson 不发布电机指令。
5. **视觉静态数据**：车辆架空或驱动禁能，发送障碍物和路线预览，检查坐标系、时间戳和 route hash。
6. **急停链路**：驱动仍禁能，验证软件急停优先级、500 ms TTL、重复 request_id 去重和 ACK。
7. **低速实车**：设置独立硬急停和安全员，在封闭平面场地从极低速开始；先直行/停止，再转向，再清扫路线。

验收最低门槛：

- 10 分钟心跳零误动作、零重复执行；
- 10000 个随机长度 UART 帧零未检出损坏；损坏帧全部 NACK/丢弃；
- 拔掉 RX 或停止 Jetson 桥接后，车辆在 300 ms 内进入安全停止；
- 重连后旧运动请求不自动恢复；
- `preview=true` 在所有情况下均不会产生 `/cmd_vel` 或位置控制目标；
- 相同 `request_id` 重发不会再次启动路线；
- 路线执行严格绑定 `route_id`、完整路线哈希和 `map_revision`。

## 9. 当前阻塞项与双方交付

### S100P 侧尚需完成

- 在 RDK OS 4.0.5 对应 BSP 中启用 UART2、禁用 I2C5，并保留旧 DTB 回滚方案；此步骤需要一次计划内重启。
- 实现独立 `cleaner-interboard` 桥，复用本机 `127.0.0.1:8088` API 与现有动作白名单；不要修改 SenseVoice/Qwen。
- 把 `J2100_D / 704001942AA = rear` 加入四路拓扑，但在获得真实 Sensor/profile/视频证据前保持 fail-closed。
- 四路相机分别完成出流、内参、畸变、车体外参和时间同步验证。

### Jetson 侧尚需完成

- 回报 JetPack/L4T 版本以及 J12 UART1 的实际 `/dev/ttyTHS*` 节点。
- 新增串口桥 ROS 包，保留现有 `fwd_control` 和 VRPN/里程计控制链。
- 完成高层 opcode 到既有路径服务的白名单映射、ACK、去重、TTL、心跳和安全停止。
- APP 仍连接 Jetson；Jetson 只把任务/状态转发 S100P，不把网络来源的任意字段直接解释为电机命令。

## 10. 官方依据

- D-Robotics：RDK S100/S100P J24 为 40-Pin Main Expansion Header，UART2 与 I2C5 复用；SW6 的 `40 PIN=0` 选择 Pin 8/10 UART2，I/O 为 3.3 V。
- D-Robotics：UART2 在默认系统中未启用，官方 UART 示例和压力测试使用 `/dev/ttyS2`，需要设备树启用 UART2、禁用 I2C5。
- NVIDIA：Orin Nano Developer Kit Carrier Board J12 Pin 8 为 UART1_TXD、Pin 10 为 UART1_RXD，扩展接口信号为 3.3 V。
- NVIDIA 支持说明：J12 UART1 的 Linux 节点随 JetPack/BSP 设备树可能不同；JetPack 6 实例为 `/dev/ttyTHS1`，应以本机 aliases/dmesg 为准。

参考链接：

- https://d-robotics.github.io/rdk_doc/en/rdk_s/Quick_start/hardware_introduction/rdk_s100/
- https://d-robotics.github.io/rdk_doc/en/rdk_s/Basic_Application/03_40pin_user_guide/uart/
- https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/linux_development/hardware_unit_test/uart_stress
- https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/orin_nano/docs/jetson_orin_nano_devkit_carrier_board_specification_sp.pdf

