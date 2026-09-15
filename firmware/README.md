# MCU 协议接入

`sanitation_mcu_protocol.h` 是无动态内存、header-only 的 C/C++ 协议骨架。调用方每次从 UART/CAN 网关重组 40 字节完整下行帧，再调用 `sanitation_decode_frame()`；只有返回 `SANITATION_DECODE_OK` 且安全状态机允许运动时才能执行。物理动作完成或失败后，使用 `sanitation_encode_ack()` 生成独立的 24 字节上行 ACK。

动作参数：

- `TURN`：`value0=angle_deg`，`value1=angular_speed_deg_s`；
- `DRIVE`：`value0=distance_m`，`value1=speed_mps`，`cleaning` 来自 flags bit1；
- `SET_CLEANER`：`value0 >= 0.5` 为开启；
- `STOP`：参数均忽略。

flags bit2 表示 `preempt`，只允许与 `STOP` 同时出现。MCU 收到 CRC/头部正确的 preempt STOP 后，必须在普通 `plan_tag/command_id` 顺序校验之前立即停止驱动和清扫机构、清空旧动作队列、作废当前计划并回 ACK；不得因为它不是“下一条正常命令”而拒绝。其他动作携带 bit2 一律视为协议错误。它用于动态障碍侵入、定位/地图过期、动作超时等主机发现的计划失效；碰撞条、雷达和硬件急停仍拥有更高优先级且不依赖此报文。

上行 ACK 的 `status` 为 `SANITATION_ACK_COMPLETED/FAILED/REJECTED`。completed 必须使用 `error_code=0`，failed/rejected 必须给非零故障码；只有实际完成的清扫 drive 才设置 `cleaning=true`。抢占停车完成帧使用收到的 `plan_tag`、保留 `command_id=0xFFFFFFFF`、`action=STOP`、`preempt=true`。`sanitation_encode_ack()` 会拒绝 cleaning+非 DRIVE、preempt+非 STOP 和 status/error 矛盾。

控制器必须拒绝旧 `plan_tag`、重复完成的 `command_id` 和跳号动作；重复收到正在执行的同一动作时回发当前状态而不是二次启动。下行解析同时拒绝保留 flag bit 和非 DRIVE 的 cleaning 位。CRC 正确不代表动作安全，急停、碰撞条、驱动故障、定位超时和近场传感器仍拥有最高优先级。

最小完成回执示例：

```c
uint8_t tx[SANITATION_ACK_FRAME_SIZE];
sanitation_ack_t ack = {
    .plan_tag = command.plan_tag,
    .command_id = command.command_id,
    .action = command.action,
    .status = SANITATION_ACK_COMPLETED,
    .cleaning = command.cleaning,
    .preempt = command.preempt,
    .error_code = 0,
};
if (sanitation_encode_ack(tx, sizeof(tx), &ack) == SANITATION_ENCODE_OK) {
    uart_write(tx, sizeof(tx));
}
```

不要在把动作放入队列或 UART/CAN 发送成功时回 completed；应在转角、里程、清扫机构或停车状态达到完成条件后回执。超时由主机和 MCU 双侧看门狗处理，失败回执不能让主机继续下一动作。

`protocol_test_vectors.json` 给出 cleaning drive、成功/失败 ACK 和抢占 STOP 的固定十六进制向量。移植到 STM32、GD32 或其他控制器后，先让固件编码结果逐字节匹配这些向量，再进行串口/CAN 硬件在环测试；不要只比较 C 结构体内存，因为编译器对齐和大小端可能不同。

目标工具链可先运行无硬件自测（当前工作区机器未安装 C/C++ 编译器，因此此命令仍需在 MCU SDK 或构建机执行）：

```bash
cc -std=c99 -Wall -Wextra -pedantic firmware/protocol_self_test.c -o protocol_self_test
./protocol_self_test
```

自测会解码固定 40 字节 cleaning drive、编码并逐字节比较 24 字节 ACK，同时验证非法 cleaning TURN 与失败状态/零错误码被拒绝。之后还必须用实际串口/CAN 网关验证拆包、重复帧、超时、复位和急停优先级。
