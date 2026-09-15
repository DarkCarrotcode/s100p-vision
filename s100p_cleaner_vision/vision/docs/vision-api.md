# cleaner-vision 元数据协议

本文件描述本阶段已经实现的协议代码。垃圾目标数据类、候选晋升、离线地图/路线规划、
`clean_point / 0x0102` 和 `follow_route / 0x0103` 的**只读预览构造器**已经实现；APP
路由、ROS 2 topic、真实 route executor、MCU ACK 和网络发布仍未实现。

## 检测帧 `cleaner.vision-detections/1.0`

每个事件包含：

- `source`：相机逻辑名；
- `frame_id`：光学坐标系名；
- 严格递增的 `frame_seq`；
- `capture_monotonic_ns` 与 `publish_monotonic_ns`；
- 输入图像宽高；
- 模型名、版本、固定输入尺寸、运行后端和可选 SHA-256；
- 每个检测的稳定 `track_id`、版本化 class id/name、置信度、像素框、归一化框和
  定位状态；
- 预处理、推理、后处理、跟踪和总耗时。

接收端可用 `FrameDetections.from_json()` 做严格解析。未知字段、缺字段、类别表不一致、
框越界、归一化框不匹配、重复 `track_id`、非单调时间或假坐标都会被拒绝。

## 定位失效关闭

无可靠深度/标定时位置必须是：

```json
{
  "valid": false,
  "method": "camera_calibration_or_depth_unavailable"
}
```

当 `valid=false` 时协议禁止携带 `frame/x_m/y_m/z_m/confidence`。这能防止把像素框或
开发假设伪装成 `map` 坐标。

## 健康状态 `cleaner.vision-status/1.0`

已实现数据类，包含相机/模型就绪、输入/推理 FPS、丢帧、最后一帧年龄和错误。
`ready` 必须严格等于“相机就绪、模型就绪且无错误”。APP 路由尚未实现。

## IPC

快速集成使用 `AF_UNIX/SOCK_DGRAM`：

```text
/run/cleaner-vision/detections.sock
```

单个 datagram 上限默认 60,000 bytes，只传元数据。发布器显式拒绝
`/run/cleaner-mcu/command.sock`。没有订阅端时丢弃当前事件并在状态中报告错误，
不缓存无限队列。

正式 ROS 2 集成应将这些字段固化为自定义 `.msg`，不长期使用 `std_msgs/String`。

## 可清扫目标与动作预览

`cleaner.garbage-target/1.0` 数据类、安全预览构造器、候选多帧确认、三门晋升和栅格
可达性/节能路径选择已经实现，但网络发布和真实执行尚未实现。只有同时满足以下条件时
才能构造 `clean_point` 预览：

- 状态为 `selected`；
- 坐标系为 `map`；
- 目标分数达到调用方阈值；
- 定位标准差不超过调用方门限；
- 单调时钟年龄未超时。

构造器没有 `execute` 参数，输出永远固定 `execute=false`、`confirmed=false`。集成测试
用现有 `cleaner_ai.actions` 和 `cleaner_ai.mcu` 验证最终仅产生
`clean_point / 0x0102 / preview=true / dispatch=null`，且不会创建 outbox。

路线层的 `build_route_planning_preview_bundle()` 对同一次 `RoutePlan` 同时生成：

- 节能绕障路线摘要；
- 直行、转向、清扫启停、目标检查点和最终停车原语；
- 绑定既有 `follow_route / 0x0103` 的结构化预览请求。

三部分必须共享同一 `route_id` 和完整计划 SHA-256。整个 bundle 固定
`execute=false`、`confirmed=false`、`motion_authorized=false`、`dispatch=null`；它不是
底盘命令，也不能替代未来逐原语 ACK 状态机。
