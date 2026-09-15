# S100P 视觉计算调度合同

## 候选角色

当前阶段 A 使用四个彼此独立的候选角色：

| 角色 | 用途 | 默认触发 |
|---|---|---|
| `obstacle` | 静态/动态障碍辅助地图证据 | 始终最高优先级 |
| `search` | 通用单类垃圾候选搜索 | 持续低成本搜索 |
| `refine` | 塑料、垃圾堆、口罩等候选语义细分 | 仅有当前候选时 |
| `surface` | 可通行表面门控 | 仅有当前候选时 |

可选第五角色 `leaf` 只处理密集 fallen-leaf patch，并与同帧 `surface` 组成不可拆分的
原子组。五角色计划必须绑定外侧 polygon 上下文环的采样数、半径规则、硬质可清扫面
语义和 0–1 门限；缺失或退回 polygon 内采样会在启动时失败关闭。

模型路径、大小、SHA-256、公开数据限制和未通过门见
`config/candidate_model_set_v1.json`。这些都是候选，不是整车可用声明。

## 计算策略

`AdaptiveComputeScheduler` 提供：

- 单帧槽；新帧覆盖未处理旧帧，队列不会增长；
- 输入帧过期直接丢弃；
- 每帧最多运行固定数量的模型任务；
- `refine`/`surface` 被选中时强制同帧运行 `search`；默认上限为三个任务，典型组合是
  `obstacle+search+一个辅助角色`，算力不足时宁可跳过辅助任务也不做跨帧 bbox 融合；
- 障碍任务固定占最高优先级；
- 其他到期任务按“相对自身周期的超期程度”排序，避免低频模型永久饥饿；
- 连续 deadline miss 后进入 `degraded`，再进入 `critical`；
- 恢复需要连续多个良好周期，避免频繁抖动；
- `critical` 关闭 `refine` 和 `surface`，保留障碍和较低频 SEARCH；
- 每帧可携带与采集时钟同域的车速及其采样时间。缺一个字段、速度在相机帧之后、非有限
  或超过配置最大支持速度时失败关闭；
- 车速超过开发阈值 0.60 m/s 时，关闭 `refine/leaf/surface`，但继续保留
  `obstacle+search`。这是把算力从候选精修让给高速安全感知，不是降低障碍频率；
- 障碍请求频率按
  `max(当前模式障碍 FPS, |车速| / 0.10 m)` 提升，使每次障碍采样间理论行程不超过
  0.10 m。两次已调度障碍帧间实际行程超限时记录
  `obstacle_spatial_sampling_violations`；
- 速度样本超过 150 ms 后不继续相信旧低速值，而按最大支持速度 5 m/s 请求 50 FPS，
  同时把空间采样状态记为失败。该请求不会制造不存在的相机帧，也不会积压；若真实相机、
  BPU 或后处理达不到，板端证据必须暴露违规，车辆安全状态应停车或限速；
- 所有调度报告固定 `motion_authorized=false`。

独立离线进程已实现 `--speed-trace`，读取逐帧
`cleaner.vision-speed-trace-sample/1.0` JSONL 并把速度采样年龄重绑定到回放单调时钟。
轨迹必须从 frame 0 连续覆盖每一帧，不能用上一条速度静默补洞；详见
`docs/speed-evidence.md`。这只是录制数据回放接口，真实 ROS 2/车辆总线速度源仍未实现。

0.60 m/s、0.10 m、150 ms 和 5 m/s 均是开发限制，不是目标车标定值；障碍间距目前按
已调度的采集帧计算，并不等价于推理成功或及时发布。生产授权还必须由主运行时的结果龄、
相机/位姿龄、停车距离和速度包络共同门控。确定性主机 smoke 位于
`evidence/speed_aware_scheduler_host_smoke_v2_2026-09-08.json`：0.2 m/s 保留
`obstacle+search+refine`；1.2 m/s/67 ms 只保留安全优先角色且两帧间行程 0.0804 m；
2.0 m/s 需要 20 FPS，60 ms 间隔产生 0.12 m 违规；过期速度按 5 m/s/50 FPS
失败关闭。它不测真实车速、能耗、HBM 或障碍精度。

当前 nominal/degraded/critical FPS 只是待测假设，不能作为 S100P 性能结果。板端阶段 B
必须分别测量：

1. 每个 HBM 单独运行的预处理、BPU runtime、后处理 P50/P95/P99；
2. 四模型按真实调度运行；
3. 精确的现有 Qwen 模型常驻并执行请求；
4. SenseVoice 空闲、连续识别两种状态；
5. BPU core、DDR、RSS、ION、温度和功耗；
6. 队列覆盖数、过期帧数、deadline miss 和降级模式时间占比。

只有并发矩阵证明障碍结果和相机/位姿证据持续新鲜，任务安全状态机才可以进一步评估
运动；调度器自身永远不授权运动。

## 板端基准入口

`cleaner_vision.board_benchmark` 是只读资源观测、显式输出报告的基准入口。它不会停止、
重启或修改 Qwen、SenseVoice，也不会安装 systemd 服务。运行前必须从
`config/board_benchmark_plan_TEMPLATE_NOT_VALIDATED.json` 生成实测计划，填入四个实际
`.hbm` 路径及板端复核后的 SHA-256；模板本身必然校验失败。

如测试可选 leaf 角色，必须从
`config/board_benchmark_plan_five_role_TEMPLATE_NOT_VALIDATED.json` 生成五角色计划，并
保留完整 `leaf_surface_gate` 合同。模板已将表面语义命名为
`sweepable_hardscape_context`；不能用旧的含 soil/gravel 通用 traversability HBM 冒充。

```bash
PYTHONPATH=/opt/cleaner-vision/current python3 -m cleaner_vision.board_benchmark \
  --plan /opt/cleaner-vision/config/board_benchmark_plan.json \
  --input /opt/cleaner-vision/replay \
  --output /var/lib/cleaner-vision/board_benchmark.json \
  --iterations 300 --frame-fps 15 --vehicle-speed-mps 1.2 \
  --require-process '<Qwen 实际命令行的稳定片段>' \
  --require-process '<SenseVoice 实际命令行的稳定片段>'
```

`--vehicle-speed-mps` 是恒定同步速度场景，只用于测量该速度下的任务组合和节拍，不能
冒充真实里程计。至少应分别测停车/清扫/巡航速度和“相机 FPS 低于车速所需障碍 FPS”的
失败场景。工具会同时常驻加载四个 HBM，按队列一调度器运行，并记录任务耗时、调度降级、Linux
load、内存/CMA、thermal zone、可读 hwmon 功率和指定进程在每个采样点的存在性。进程
命令行匹配会排除基准进程及其父进程链，避免 CLI 参数自匹配；它仍只证明“另一个匹配
进程存在”，不证明服务健康，必须与第 15 节回归和真实业务请求记录配对。
当前单输出语义图解码器只暴露总耗时，因此该角色的预处理/BPU/后处理分段保持 `null`，
不能拿总耗时冒充 BPU latency。任何生成报告均固定
`qualification_updated=false`、`motion_authorized=false`。
