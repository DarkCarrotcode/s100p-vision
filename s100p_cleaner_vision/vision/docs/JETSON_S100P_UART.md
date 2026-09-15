# Jetson Orin Nano ↔ RDK S100P UART 对接

## 已实现边界

链路固定为：

```text
APP → Jetson → 3.3 V UART → cleaner-interboard(S100P)
    → 127.0.0.1:8088 cleaner-ai → SenseVoice/Qwen/结构化动作验证
    → cleaner.lower-command/1.0 → UART → Jetson ROS1/底盘执行器
```

`cleaner-interboard` 是独立进程，不替换 SenseVoice、Qwen、APP API、Agent 或既有高层
opcode。它只接受以下路由：

- `GET /v1/health`
- `GET /v1/actions`
- `POST /v1/semantic/plan`
- `POST /v1/command`
- `POST /v1/safety/stop`

语音二进制、任意 URL、shell、PWM、轮速和 CAN 原始帧都不能从该链路穿透。实时摇杆仍应使用
带 lease/deadman 的独立通道，不能伪装成可靠离散任务。

每帧包含 `CLNR` 魔数、协议版本、32 位长度、CRC32 和严格 JSON 信封；单帧最大 64 KiB。
消息含 `sequence`、`request_id`、发送端、时间与类型。`app.response` 和
`lower.command` 要求 Jetson 以同一 `request_id` 和 `received_kind` ACK；S100P 250 ms
未收到 ACK 时最多重发三次。APP 请求按 `request_id` 去重。CRC 正确但 schema 非法的数据
会被拒绝，不会进入 cleaner-ai。

## 硬件接线（只能断电操作）

两端均为 3.3 V 逻辑 UART，不需要也禁止连接两块板的 3.3 V/5 V 电源脚：

| S100P J24 | Jetson Orin Nano J12 | 连接 |
|---|---|---|
| 物理 Pin 8 / UART2_TX | 物理 Pin 10 / UART1_RX | TX → RX |
| 物理 Pin 10 / UART2_RX | 物理 Pin 8 / UART1_TX | RX ← TX |
| 任一经万用表/原理图确认的 GND | Pin 6 或 Pin 9 GND | GND ↔ GND |

不要接 12 V PoC、不要接 5 V、不要热插拔。线较长或与电机线并行时，TTL UART 抗干扰不足，
应在两端增加隔离/ESD 后改用 RS-485 或 CAN；当前排针直连仅用于短距离台架联调。

S100P 的 UART2 与 I2C5 复用。官方 RDK S100 文档要求把 SW6 的 `40 PIN` 位切到 `0`
（UART2），且 UART2 默认在设备树禁用。切换 SW6 必须关机、断开 DC 电源后进行。当前
RDK OS 4.0.5 实测 `/dev/ttyS2` 为 `uart:unknown`，所以服务启动前检查必然拒绝运行。
在用户完成 SW6 后，仍需按当前 4.0.5 BSP 的官方方法把 `uart@394C0000` 设为 `okay` 并
应用 `peri_uart2` pinctrl；这一步涉及设备树和重启，未在本轮擅自执行。

Jetson 开发套件 J12 的 Pin 8/10 是 3.3 V UART1。实际设备名随 JetPack/L4T 版本可能是
`/dev/ttyTHS0` 或其他映射，必须用 Jetson-IO、设备树和本机回环确认，不能只按名字猜测。

## S100P 部署状态与启用步骤

安装位置：

```text
/opt/cleaner-interboard/current
/etc/cleaner-interboard.env
/etc/systemd/system/cleaner-interboard.service
```

默认参数是 `/dev/ttyS2`、115200、8-N-1、无流控、本机 API
`http://127.0.0.1:8088`。Token 继续来自既有 `/etc/cleaner-ai.env`，没有复制到源码或
Jetson。

接线和设备树完成后先执行：

```bash
PYTHONPATH=/opt/cleaner-interboard/current \
  CLEANER_INTERBOARD_DEVICE=/dev/ttyS2 \
  python3 -m cleaner_vision.interboard_bridge --preflight-only
```

必须看到 `kernel_uart_registered=true` 和 `ready=true`。然后仅做 TX/RX 短接回环，确认无
丢帧后才能：

```bash
systemctl enable --now cleaner-interboard.service
```

启用服务不等于允许运动。Jetson 端仍须验证 `cleaner.lower-command/1.0` 的 CRC、有效期、
opcode 白名单和 `request_id`，并保留急停、碰撞/跌落保护、200 ms 级 watchdog；
`preview=true` 永远不得下发到底盘。

## 四相机映射

四路 2×2 扩展板角色固定为：

| 端口 | 料号 | 角色 | 当前资格 |
|---|---|---|---|
| J2100_A | 704001945AA | `front` | 仅 GMSL lock/serializer 有只读证据，未出流 |
| J2100_B | 702000865AA | `front_left` | 物理角色已确认，链路/模式/流未验证 |
| J2100_C | 702000865AA | `front_right` | 物理角色已确认，链路/模式/流未验证 |
| J2100_D | 704001942AA | `rear` | 物理角色已确认，链路/模式/流未验证 |

不得因为 942AA 与 945AA 料号相邻，就把 942AA 自动写成 ISX031、extra_mode 12 或 VC3。
这些字段只能由逐路身份和稳定实流证据补齐。四路调度预算为障碍
`左/前/右/后=3/8/3/4 Hz`，垃圾搜索 `1/3/1/1 Hz`，名义合计 24 jobs/s；倒车时后路障碍
优先，降级时先削减垃圾搜索而不削减障碍频率。
