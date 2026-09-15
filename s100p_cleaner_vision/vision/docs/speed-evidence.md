# 离线车速证据合同

## 范围

`cleaner.vision-speed-trace-sample/1.0` 是多模型**离线回放**的逐帧车速输入，解决此前
`MultiModelCycleRunner.process()` 虽能接收车速、但独立回放进程没有可用入口的问题。
它不是 ROS 2 odometry topic、CAN/MCU 协议、实时车辆速度源或实车资格证据。

每个非空 JSONL 行必须且只能包含：

```json
{
  "schema": "cleaner.vision-speed-trace-sample/1.0",
  "frame_seq": 0,
  "vehicle_speed_mps": 1.2,
  "sample_age_ms": 5.0
}
```

- `frame_seq` 必须从 0 开始连续递增，一帧对应一条速度证据；
- `vehicle_speed_mps` 为有符号纵向速度，负数表示倒车；当前开发绝对值上限为 5 m/s；
- `sample_age_ms` 是速度采样相对该相机帧采集时刻的年龄，不使用板端错误的墙上时间；
- 回放器把该年龄重绑定到当前进程的单调时钟，再把速度值和原始采样时刻同时传入调度器；
- 空行、未知字段、NaN/Infinity、负年龄、缺帧、重复/跳号和超速全部拒绝；
- 指定轨迹但请求帧数超过轨迹长度时失败关闭；`--frames 0` 时恰好回放轨迹长度。

示例文件
`config/replay_speed_trace_example_NOT_VEHICLE_VALIDATED.jsonl` 故意包含低速、巡航、
高速以及 151 ms 过期证据，用于触发不同调度分支，不代表目标车速度包络。

## 校验与回放

仅校验结构、哈希和范围：

```bash
PYTHONPATH=/opt/cleaner-vision/current python3 -m cleaner_vision.speed_trace \
  /opt/cleaner-vision/current/config/replay_speed_trace_example_NOT_VEHICLE_VALIDATED.jsonl
```

加入离线多模型回放：

```bash
PYTHONPATH=/opt/cleaner-vision/current python3 -m cleaner_vision.multimodel_service \
  --plan /opt/cleaner-vision/config/board_benchmark_plan.json \
  --input /opt/cleaner-vision/replay \
  --output /var/lib/cleaner-vision/multimodel_cycles.jsonl \
  --fps 15 --frames 0 \
  --speed-trace /opt/cleaner-vision/current/config/replay_speed_trace_example_NOT_VEHICLE_VALIDATED.jsonl
```

回放汇总会记录轨迹路径、SHA-256、速度范围、最大样本年龄、消费条数、过期周期和障碍
空间采样失败周期，并固定 `live_odometry_validated=false`、`motion_authorized=false`。

## 实车接口仍需实现

阶段 C/D 必须用相机采集时钟同域的真实里程计/轮速证据替代本轨迹适配器。正式接口至少
还需要序列号、来源、协方差/质量、时钟域、接收时刻、乱序与断流处理；接入 ROS 2 或车辆
总线后应复用同一调度器的 150 ms 时效门，并把缺失/过期速度接入主运动 STOP 门禁。
在那之前，不得把本 JSONL 回放称为实时里程计接入。
