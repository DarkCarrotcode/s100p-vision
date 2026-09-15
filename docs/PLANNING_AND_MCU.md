# 清扫路径规划与 MCU 接口

## 输入、输出与安全边界

规划器读取持久化语义栅格：静态障碍层、按真实时间衰减的动态障碍层，以及不会被当作障碍的垃圾置信度/观测次数层。输入起点为地图坐标系中的 `(x, y, yaw)`；输出为可视化路线、目标访问次序以及 MCU 可直接翻译的基础动作序列。生产配置要求垃圾至少由两帧确认，单帧检测仍可显示标注，但不会立即触发车辆清扫动作。

地图另有与可清扫垃圾完全隔离的 `candidate_litter_score/hits/last_seen_s` 三层。公开 pLitter 等未证明场景适配的 `candidate_*` 检测即使连续确认，也只在黄色候选层短暂保留，默认 5 秒 TTL；A* 目标提取只读取绿色 `litter_score/hits`，因此候选地图直接规划必然得到零清扫目标。候选只能由 `promote_candidate_litter.py` 晋升：验证 JSON 必须绑定精确源 NPZ 哈希，且 `traversable_surface`、`within_cleaner_capacity`、`hazard_clear` 三门均为 true，每门有非空方法和证据 SHA-256，并记录具名审核者及带时区时间。晋升只复制指定半径内达到时间确认数的 cell，源图不覆盖，输出图和 receipt 均带哈希。此门禁解决“识别像垃圾但位于草坡/水边、体积超出扫盘能力或存在燃烧/尖锐危险”的决策边界；后续可把人工门替换为经目标车验收的表面模型、3D 尺寸估计和危险分类器，但不能删除三项语义。

静态障碍采用“立即阻断、再次观察后决定是否持久”的保守生命周期。单帧端点按正常占据概率马上进入规划和在线路线监视；默认 1 s 内同一 cell 获得不同时间戳的第二次命中后持久保留。同帧重复框不增加 hit 或端点 log-odds。未确认端点超过窗口也不能全图按时钟删除：只有该 cell 连续进入三张不同时间戳、相机位姿和道路平面均有效的新地面视场，且没有落入当前任何静态/动态前景接地带向远处延伸的遮挡阴影，三次均未重新检出，才撤销；当前帧检测先写图并清零 miss，随后才执行清理。相机转向、证据同步失败、cell 已离开视场或被前景遮挡时均不累计 miss、继续当作障碍。

视觉射线的自由空间证据还有两个安全约束。第一，另一目标的远射线不能直接降低任何已有静态候选的概率：未确认候选只能走上述三次无遮挡可见 miss，已确认候选则保持到合格的独立自由空间证据或显式地图重置。第二，当前检测端点先把该层的负 log-odds 提升到零，再增加占据证据；因此一个人或锥桶即使突然出现在此前长期为空的 cell，也会由本帧立即阻断，不会被旧场景的累计空闲先验抵消。这个视觉负证据仍不能替代独立雷达/超声安全链。

检测置信度与地图占用概率承担不同职责。冻结的类别阈值决定一个检测是否进入地图；一旦静态/动态障碍通过该门，接地带端点就写入一次完整的 `occupied_probability` 证据（默认 0.72），从而高于规划器默认 0.62 占用阈值。旧式 `logit(occupied_probability)×score` 会让已通过 0.20 类别阈值的障碍只有约 0.547 概率，造成画面已标注但 A* 仍可直穿。检测分数仍保存在审计记录中，并只缩放沿单目射线产生的间接自由空间证据；误检的撤销由冻结阈值、动态衰减及静态三次无遮挡可见 miss 生命周期负责。部署配置必须保持 `occupied_probability > planner.obstacle_probability`：规划器构造时不满足就抛错；若在线计划监控的独立阈值发生不兼容漂移，执行中的运动计划会被判为无效并进入抢占停车流程。最终数值仍须用目标车 validation/test 和独立安全传感器验证。

一个实例的投影接地点也不是三个独立点障碍。只有检测框时使用左—中—右底边三点；若模型提供实例 polygon，则在最多 17 个均匀横向采样位置与所有轮廓边求交，选取图像 y 最大的逐列下包络。这样只投影最可能接地的下轮廓，不会把车辆、行人或护栏的整个竖直 mask 错铺到地面，同时能保留斜边和弯曲底边。地图按从左到右的顺序连接所有相邻点并施加相同的一格接触保护带，因此宽车、横向护栏或墙面在底边形成连续占据，不会给 A* 留下虚假缝隙。每帧审计结果记录 `contact_geometry/contact_pixel_count/contact_projected_count`；若部分点因地平线、背投或最大距离被过滤，可直接发现。任意完整地面占用面仍应结合深度/雷达轮廓，单目下包络只是保守近似。

垃圾确认按相机采集的单调时间戳执行，而不是简单累计整个任务周期：默认 `litter_confirmation_hits=2`、`litter_confirmation_window_s=1.0`、`litter_confirmation_radius_m=0.30`。未达到确认数的 cell 超过窗口会同时清除分数、hit 和时间戳；不同采集时刻的近期 footprint 可在限定 cell-to-footprint 半径内迁移未确认证据，以容忍投影/定位小幅抖动；相同时间戳的重复框不增加 hit。关联以 8 连通 footprint 分量为单位，按最近距离一对一匹配：历史 hit/score 只传给对应的新分量，不能广播给同一帧的远处新垃圾，也不能由一个旧分量克隆确认两个新分量。实现只扫描固定关联半径内的离散偏移，不构造两个大 polygon 的像素笛卡尔距离矩阵。达到确认数后成为持久目标，车辆驶离相机视野也不会把它误删，只有对应清扫动作完成 ACK 才清除。序列处理器要求规划器的 `minimum_litter_observations` 不低于地图确认数，避免未确认标注提前触发绕行清扫。旧 NPZ 没有时间层时仍可读取，但正式运行应重新建立带采集时间戳的地图。

动态层除当前接地点外，还可包含两帧确认后的短时速度预测走廊。预测在去除本车运动后的地图坐标中完成，半径随时间扩大、置信度衰减；规划器仍按统一动态概率阈值和动态安全包络处理，因此现有 A*、路线监视和 STOP/ACK 状态机无需理解某个视觉 tracker 的内部格式。预测使用每帧替换的独立临时层并与真实动态层取更保守概率，只提高占据，绝不把预测路径之前的格子清为空闲，也避免重复预测永久饱和地图。

视觉规划不是安全控制器。急停、碰撞条、超声/雷达近场停车和驱动器故障保护必须在独立实时链路执行；任何安全输入都能抢占当前动作。规划器只在安全链允许运动时下发下一条动作。

每份计划同时记录生成时的 `source_map_lineage_id`、`source_map_revision` 和完整 `safety_envelope`。地图 lineage 是创建时生成并随 NPZ 持久化的 128-bit 身份；revision 相同但 lineage 不同的两个栅格绝不视为同一地图。语义栅格在障碍、垃圾、动态衰减或清扫 ACK 改变状态时递增 revision，并在 NPZ 保存/恢复。主机执行期间不能把整份 MCU 动作一次性交给不可撤销队列：`RollingPlanSupervisor` 持续将当前位姿投影到未完成路线，只检查车辆当前位置及前方剩余段，并在同一 lineage 的最新静态/动态图上重新计算连续安全净空。默认还要求计划年龄 ≤5 s、地图年龄 ≤0.5 s、横向偏离 ≤0.5 m；若安全包络给出更小的底盘跟踪 P95，则采用二者较小值作为偏离门槛。新垃圾即使不阻断路线，也会由计划年龄触发下一轮滚动优化。

以下任一条件都会将计划置为 `STOP_PENDING`：地图或计划过期、定位落在地图外、路线越界、位姿偏离、地图 revision 回退、计划缺失/声明了过小安全包络，或静态/动态障碍侵入各自所需连续净空。此时主机先发送带抢占标志的 STOP；在收到该 STOP 的 ACK 之前，状态机禁止生成或下发任何替代运动计划。ACK 后才以最新位姿、最新地图和同一安全包络运行 A* 与目标束搜索。

在线调度器的相机、障碍结果及相机时刻位姿对齐时效也接入相同状态机：`RollingPlanSupervisor.observe_runtime_safety()` 在 `motion_authorized=false` 时把执行中路线切到 `STOP_PENDING` 并产生相同的 preempt STOP。随后摄像头/定位恢复或障碍模型重新成功并不会自动恢复旧计划；必须先收到停车 ACK，再用最新位姿、地图和证据生成新计划，避免故障期间车辆位移后沿旧轨迹继续行驶。

## 空间误差预算与分层障碍膨胀

静态障碍要求的中心线净空为：

`C_static = R_vehicle + M_engineering + E_map/perception,p95 + E_localization,p95 + E_tracking,p95`

动态障碍再增加：

`C_dynamic = C_static + V_dynamic,max·(T_obstacle-age,p99 + T_reaction,p95 + T_brake,p95) + D_vehicle-stop,p95`

所有项按最坏方向相加，不假设误差会相互抵消。独立地图 P95 已包含投影与定位时，包络生成器只把 `max(0, E_map - E_localization)` 归入感知项，避免定位重复计数。动态运动项只膨胀动态层；如果把它粗暴施加到墙/路缘，窄但实际安全的走廊会无谓变成不可达，增加绕行、时间和能耗。

定位行记录 `reference_xy_m/estimate_xy_m`；跟踪行记录参考线段与实际位置；动态响应行记录障碍最大速度、障碍证据龄、反应时间、制动时间和从抢占 STOP 到静止的距离。例如：

```json
{"type":"localization","sample_id":"loc-001","reference_xy_m":[3.0,1.0],"estimate_xy_m":[3.04,0.98]}
{"type":"tracking","sample_id":"trk-001","run_id":"run-01","reference_segment_xy_m":[[0,0],[20,0]],"actual_xy_m":[3.0,0.06]}
{"type":"dynamic_response","trial_id":"stop-01","maximum_dynamic_obstacle_speed_mps":1.5,"obstacle_age_s":0.18,"reaction_time_s":0.12,"braking_time_s":0.30,"vehicle_stop_distance_m":0.35}
```

```powershell
python tools/analyze_motion_safety_trials.py `
  --input data\vehicle_safety\measurements.jsonl `
  --output output\vehicle_safety\motion-v1 `
  --evidence-scope target_vehicle

python tools/build_spatial_safety_envelope.py `
  --output configs\spatial_safety_target_v1.json `
  --vehicle-radius 0.35 --safety-margin 0.10 `
  --camera-calibration-report output\target_calibration\calibration_report.json `
  --map-acceptance-report output\target_vehicle_v1\map_acceptance.json `
  --vehicle-localization-report output\vehicle_safety\motion-v1\localization.json `
  --control-tracking-report output\vehicle_safety\motion-v1\tracking.json `
  --dynamic-response-report output\vehicle_safety\motion-v1\dynamic_response.json
```

命令行中的误差/时间参数只是缺报告时的软件回退值；提供报告后使用报告 P95/P99。默认报告门槛为定位与跟踪各 ≥100 样本、跟踪 ≥5 次运行、动态停车 ≥10 次，定位/横向跟踪 P95≤0.15 m、障碍龄 P99≤0.25 s、反应 P95≤0.20 s、制动 P95≤0.50 s、停车距离 P95≤0.80 m。地图报告必须是当前 `sanitation-map-acceptance/2`，具有未放宽门槛、固定二值阈值、完整内容 ID、关键行驶区障碍像素/组件召回和独立真值检查；旧 `/1` 或只写 `passed=true` 的文件不能生成合格包络。生成包络前会重新校验 manifest/逐文件哈希、拒绝重复四件套，并从 100 对源栅格与 mask 重算报告，不能只信任报告摘要。只有相机、独立地图、定位、跟踪和动态响应五类报告均为 `evidence_scope=target_vehicle` 且合格，生成包络才带 `qualified_for_target_vehicle=true`。包络、报告与输入均哈希/不可覆盖；任何硬件、限速、载荷、轮胎、刹车、相机、定位或调度时延变化都要重测。

## 当前代价函数

单段路线由带朝向状态的 A* 搜索得到。每一步代价由路程、转向、未知区域和近障碍区四部分组成：

`J_path = distance + λ_turn·|Δyaw| + λ_unknown·distance + λ_clearance·distance`

障碍按上述静态/动态包络分别膨胀。实现还额外计入一个占用栅格的半对角线：占用格是有面积的方块而不是无尺寸的中心点，因而离散 A* 的可行路径在连续地图坐标中仍保留所要求的净空。候选垃圾簇按累计垃圾置信度提供收益：

`J_target = J_path / (1 + λ_reward·log(1 + litter_score))`

这使系统倾向于先处理近处、高置信度或较大垃圾簇，同时避免为了极小目标付出很长绕行。目标顺序不再只做单步最近邻：每条候选腿仍由障碍感知、带朝向 A* 生成，并缓存相同“起点格+量化朝向+目标格”的搜索结果。命令行和 Python API 现在都默认 `route_search_mode=auto`：提取目标不超过 4 个时，用动态规划保留每个“到达格+真实到达航向+剩余目标+已服务腿数”的最低累计目标值；超过 4 个时自动退回 `route_beam_width=4` 的有界束搜索。若最近候选全部被墙体隔离，束搜索还会继续检查较远目标，不会误把整张地图宣告为不可达。

完成相同数量、相同总置信度目标的路线按下式比较：

`J_route = E_est + λ_time·T_est - λ_reward·Σ[log(1 + serviced_score_k) / k]`

第一项偏向低能耗，第二项避免为了极小能耗差异选择明显更慢的路线，第三项让高置信或大面积垃圾更早完成；`k` 是服务顺序。一个扫盘落点只有在多个相邻服务点各自分配的**全部垃圾格中心**都位于真实 `cleaning_radius_m` 内时，才把它们的 `clean_score` 和 `cell_count` 聚合为本次实际覆盖收益；只满足服务点中心距离的近邻不会虚报其外缘覆盖。精确模式逐腿增量构建与最终计划相同的转向、分区速度、清扫提前量和能耗估算，首先最大化可服务目标数及总分，再最小化上式；因此“精确”只表示在已提取服务目标和每对状态唯一缓存 A* 腿构成的离散搜索空间内最优，不表示连续几何路径、动态环境或真实电池能耗全局最优。束宽 1 等价于低开销贪心；目标较多时使用 beam-4 与滚动重规划，以响应动态障碍。

A* 的八邻域扩展和后续 waypoint 平滑都禁止斜穿障碍角。平滑直线按 Bresenham 相邻步检查：若一步同时改变 row/col，则两个正交侧邻格必须都未被膨胀障碍占据；因此平滑只会删除真正视线可达的中间点，不能把搜索阶段的安全绕行重新变成两个障碍格公共角上的擦边直线。该规则作用于最终生成 turn/drive 的 waypoint，而不只是搜索内部节点。

连通垃圾区域不会无条件压成一个质心：当叶堆/地面 mask 超过 `cleaning_radius_m` 可覆盖范围时，会迭代拆分为多个服务点，直到每个高置信栅格中心都被某个真实米制扫盘半径覆盖，再对这些服务点做路线排序。目标拆分不得用 `max(1, radius/resolution)`，ACK 清除也不得用取整后的栅格半径替代物理半径；数组遍历边界可向上取整，但资格判断始终用米制欧氏距离。`maximum_targets` 仍是单轮实时性保护上限，但提取器不再在这里截断地图目标。当提取数超过上限时，规划器先用与 A* 一致的八连通和禁止斜穿角规则计算起点自由连通分量，再从可达目标中按分数稳定选择前 N 个；封闭障碍另一侧的高分目标直接进入 `unreachable_target_ids`，不会占用实时批次而让车辆错过同侧可清扫目标。`route_search` 以 `precheck_unreachable_target_count` 审计这部分数量，要求 `mapped=selected+deferred+precheck_unreachable`。没有批次压力时跳过该全图遍历，由已有 A* 分类目标，避免给普通小任务增加固定延迟。其余可达目标写入 `deferred_targets`，每项保留 `target_id/row/col/x_m/y_m/score/cell_count`。完整延期记录以及本轮 `litter_threshold/minimum_litter_observations` 进入 `plan_id`；坐标、分数、ID 列表或摘要不一致都会在加载时拒绝。完成本轮最后一条正常 STOP 且收到 completed ACK 后，若计划仍有 `deferred_targets`，主机自动进入 `REPLAN_REQUIRED`；因为 MCU 已证明停车，无须再发送一次抢占 STOP。下一批必须使用 ACK 提交后的地图和最新位姿重新规划。即使延期为空，只要旧计划快照之后写入的残余/新垃圾按本轮冻结门槛仍成立，也会触发 `new_or_residual_litter_after_completed_stop`。只有延期、不可达和 ACK 后合格垃圾证据都为零时，ACK 事件才报告 `mission_complete=true`，因此“延期”“残余/新垃圾”“障碍不可达”和“任务完成”是相互独立的状态。

能耗是可标定估算，不是未经测量的电池真值：

`E = k_drive·distance + k_turn·|Δyaw| + P_idle·time + P_cleaner·cleaning_time`

其中 `P_cleaner` 是清扫机构在整车空闲基线之上的增量功率，不是风机/滚刷开启后的整车总功率。标定时应让相机、视觉程序、定位和实际部署的千问模型保持常驻，使 `P_idle` 吸收真实并发基线；否则用“只跑底盘”的系数预测比赛工况会系统性偏低。

实车至少准备 8 条标定试验与 4 条完全独立的验证试验。试验组合必须分别激励直行距离、绝对转角、总时长和清扫开启时长，包含静止空闲、纯直行、纯转向、静止清扫及混合路线。目标车档不接受手填 `energy_wh`：每条试验必须绑定一份不可变原始 BMS JSON，工具从其中单调递增的功率或电压/电流采样做梯形积分，再以非负最小二乘回归四个系数。标定/验证还必须使用不相交的 session 和 capture group，避免把同一连续采集拆成“独立验证”：

```json
{
  "evidence_scope": "target_vehicle",
  "dataset_fingerprint_sha256": "<64-hex>",
  "trials": [
    {
      "trial_id": "drive-01",
      "session_id": "2026-04-01-am",
      "capture_group_id": "straight-20m-01",
      "distance_m": 20.0,
      "turn_deg": 0.0,
      "duration_s": 24.0,
      "cleaning_duration_s": 0.0,
      "bms_log": {
        "path": "raw_bms/drive-01.json",
        "sha256": "<64-hex>"
      }
    }
  ]
}
```

```powershell
python tools/calibrate_energy_model.py `
  --calibration data\vehicle_energy\calibration.json `
  --validation data\vehicle_energy\validation.json `
  --output output\vehicle_energy\calibration_report.json `
  --evidence-scope target_vehicle
```

默认资格门槛为：标定样本 ≥8/2 session/4 group、归一化设计矩阵秩为 4、条件数 ≤20、独立验证样本 ≥4/1 session/2 group、验证 MAPE ≤15%、R² ≥0.80，且系数全部非负。`sanitation-energy-calibration/2` 报告绑定两份试验清单、所有原始 BMS 日志及规范化内容 ID，不允许覆盖；加载时会重新积分和拟合，而不是只相信报告中的 `qualified=true`。目标车 `sequence` 会直接用报告中的四项 `planner_config` 替换代码占位值；每次改变车重、轮胎、清扫机构、速度控制、视觉/千问并发模型或部署版本都应重标定。`output/energy_calibration_demo/` 只用已知系数生成合成能量，作用是验证数学与 JSON 流程，不能作为 BMS 或真车证据。

## MCU 动作协议

`plan.json` 顶层包含 `protocol_version=sanitation-mcu/1`、`plan_identity_schema=sanitation-plan-identity/2` 和完整内容计算的稳定 `plan_id`。身份摘要绑定起点、地图 lineage/revision、清扫半径、安全包络、速度参数、每个目标坐标、waypoint、不可达目标及全部命令；修改目标坐标但沿用旧 ACK 会在提交前失败。`commands` 数组按 `id` 严格递增；每条硬件动作都有 `requires_ack=true` 和按动作预计时长生成的 `timeout_s`，基础动作如下：

| action | 必需字段 | 含义 |
|---|---|---|
| `turn` | `angle_deg`, `angular_speed_deg_s` | 原地相对转向；正值逆时针 |
| `drive` | `distance_m`, `speed_mps`, `cleaning` | 沿当前朝向直行指定距离 |
| `set_cleaner` | `enabled` | 开关清扫机构 |
| `target_reached` | `target_id`, `clean_score`, `ack_after_command_id` | 软件检查点；绑定此前最后一条清扫 drive |
| `stop` | 无 | 正常停止并等待新计划 |

串口/CAN 网关应原样携带 `plan_id`，并对每条动作维护 `id`、CRC、超时、ACK 和幂等重发。只有收到动作完成 ACK 才推进到下一条；里程计偏差超过阈值、障碍进入制动区、定位失效或超时后，立即停车并丢弃剩余动作，使用最新位姿和地图重规划。`target_reached` 是 `requires_ack=false` 的软件检查点，不应直接驱动电机。规划器为它写入 `ack_after_command_id`，只有该 command 确实是 `cleaning=true` 的 drive 且按序收到 completed ACK，主机才可提交对应目标。

生产提交读取 MCU 原始 ACK 字节流，而不是人工填写 target ID：

```powershell
python -m sanitation_vision.cli clean-commit `
  --grid current_grid.npz --plan plan.json `
  --ack-log completed_acks.bin --evidence-scope target_vehicle `
  --output grid_after_ack.npz
```

该命令拒绝 CRC 错误、异计划、乱序、重复、动作不符、清扫状态不符、failed/rejected、未到达清扫 checkpoint、计划内容篡改、地图 lineage 不同、地图 revision 回退和输出覆盖。清扫半径冻结在计划身份中，不能在 ACK 时扩大。输出新地图和 `*.npz.commit.json` 收据，绑定输入地图、计划、ACK 日志和输出地图的 SHA-256。地图逐格保存最后证据 revision：ACK 只清除计划生成时已存在的垃圾证据；计划生成后新观察到的残余/新垃圾即使落在清扫半径内仍保留，供下一轮二次清扫。已提交的 `plan_id:command_id:target_id` 随地图持久化，同一 ACK 换输出文件重放也会拒绝。开发烟测仍可使用 `--target-id`，但 `target_vehicle` 模式禁止。

建议状态机：

```text
IDLE -> RECEIVE_PLAN -> EXECUTE -> VALIDATE_BINARY_ACK -> EXECUTE
                         |  final normal STOP ACK + deferred/residual/new targets
                         +------------------------------------------> REPLAN_REQUIRED
                         |  final normal STOP ACK + no deferred/unreachable
                         +------------------------------------------> HOLDING_STOP / MISSION_COMPLETE
                         |  new obstacle / stale map / deviation / timeout
                         v
                    PREEMPT_STOP_PENDING
                         |  CRC/plan/id/action/status 合格的 preempt STOP ACK
                         v
                    REPLAN_REQUIRED -> RECEIVE_PLAN

HOLDING_STOP + unreachable targets + fresh changed map + retry interval
                         --------------------------------> REPLAN_REQUIRED
                         （车辆已停车，不重复发送 preempt STOP）

独立雷达/超声/碰撞条 -----------> HARD_EMERGENCY_STOP
```

暂时不可达目标使用有界低频重试：`minimum_unreachable_replan_interval_s` 默认 2 秒，负数、NaN 或无穷值会在监督器构造时拒绝。只有当前地图 revision 晚于计划来源、地图龄不超过 `maximum_map_age_s`、位姿仍在地图内且间隔到期时才请求新计划；这既允许行人或车辆离开后恢复工作，也避免静态围栏前按每个相机帧重跑规划。该重试只授权“重新计算”，不会自行授权车辆运动；新路线仍须通过原有安全门禁和 MCU ACK 流程。

### 定长二进制帧

`python -m sanitation_vision.cli mcu-export --plan plan.json --output mcu_plan.bin` 会把硬件动作编码为 40 字节小端帧；`target_reached` 是软件检查点，不下发 MCU。帧布局如下：

| 偏移 | 类型 | 字段 |
|---:|---|---|
| 0 | `uint16` | magic=`0xA55A` |
| 2 | `uint8` | version=`1` |
| 3 | `uint8` | action：1 turn、2 drive、3 set_cleaner、4 stop |
| 4 | `uint64` | 十六进制 `plan_id` |
| 12 | `uint32` | command id |
| 16 | `uint32` | flags：bit0 要求上行 ACK、bit1 drive cleaning、bit2 preempt STOP |
| 20 | `float32` | value0：角度/距离/清扫开关 |
| 24 | `float32` | value1：角速度/线速度 |
| 28 | `float32` | 预留 value2 |
| 32 | `uint32` | timeout ms |
| 36 | `uint32` | 前 36 字节的 CRC-32/ISO-HDLC |

仓库同时提供 Python 编码、解码和 CRC 破坏测试；MCU 侧应按相同结构体显式逐字段解析，不要依赖 C 结构体默认对齐。当前样例 `plan.json` 生成 19 个硬件帧（760 bytes）和 3 个软件检查点；局部速度分区会增加少量 drive 帧。bit2 只允许出现在 STOP：MCU 校验 CRC/头部后必须在普通 `plan_tag/command_id` 顺序检查之前执行它，停止驱动和清扫机构、清空旧队列并作废旧计划；非 STOP 携带 bit2 必须拒绝。二进制协议解决传输确定性，但不取代 CAN 自身序号、总线超时、硬件看门狗和独立急停。

### MCU 上行完成 ACK

上行 ACK 是独立的 24 字节小端帧，不能把下行命令原样回显当作完成证明：

| 偏移 | 类型 | 字段 |
|---:|---|---|
| 0 | `uint16` | ACK magic=`0x5AA5` |
| 2 | `uint8` | version=`1` |
| 3 | `uint8` | status：0 completed、1 failed、2 rejected |
| 4 | `uint64` | 下行计划的 `plan_id` |
| 12 | `uint32` | 已完成/失败的 command id |
| 16 | `uint8` | action：与下行 1–4 相同 |
| 17 | `uint8` | flags：bit0 drive cleaning、bit1 preempt STOP |
| 18 | `uint16` | error code；completed 必须为 0，失败/拒绝必须非 0 |
| 20 | `uint32` | 前 20 字节 CRC-32/ISO-HDLC |

主机严格从第一个硬件命令开始核对 ACK 顺序；重复/跳号 ACK 不推进状态。普通清扫 checkpoint 只接受与计划一致的清扫 drive ACK。抢占 STOP 使用保留 command id `0xFFFFFFFF`、action=stop、preempt=1；`RollingPlanSupervisor.acknowledge_preempt_stop()` 只接受这种二进制帧。仅供无 MCU 合成试验的字符串捷径已显式命名为 `acknowledge_preempt_stop_development()`，不得接入量产路径。

`output/cleaning_ack_demo_v1/report.json` 是清扫事务合成证据：3 个有序完成 ACK（72 bytes）推进到首个清扫 checkpoint，旧计划证据被清除，而计划后位于同一清扫半径内的新残余证据保留；再次观察后该残余形成下一份计划的目标。报告还故障注入 ACK 重放、跳过首条命令、异计划、CRC 损坏和目标坐标篡改，五者均失败关闭，并保存输入/输出/收据 SHA-256。它验证协议和持久化语义，不是实车 MCU、清扫效果或时延证据。

运行中的计划可通过最新快照进行离线/集成检查：

```powershell
python tools/assess_plan_runtime.py `
  --plan active_plan.json --grid latest_grid.npz `
  --pose-x 1.0 --pose-y 0.0 --pose-yaw 0 `
  --now-s 10.20 --plan-created-s 10.00 --last-map-update-s 10.20 `
  --safety-envelope configs\spatial_safety_target_v1.json `
  --output output\runtime_assessment.json
```

返回码 0 表示当前剩余路线仍有效；返回码 2 表示必须抢占停车并重规划。时间戳必须来自同一个单调时钟，不能混用 UTC 与设备 uptime。

## 速度与能耗调参

- 空旷区使用 `cruise_speed_mps`；障碍膨胀外的额外缓冲带内自动切换到 `cautious_speed_mps`。平滑长线段按半个栅格分辨率切分，只让实际穿过近障碍缓冲带的局部子段降速；`cautious_gap_merge_m`（默认 0.30 m）把邻接谨慎区的短巡航岛保守并入低速区，防止底盘在 5–20 cm 小段间来回切速。
- 低速命令不能在障碍区边界瞬时生效。规划器按 `d_preview = v_cruise*t_latency + (v_cruise²-v_cautious²)/(2*a_decel)` 向前扩展低速命令；默认示例为 0.953 m，半格采样保守向上取整。相邻同速区合并为一个 drive，但保留 `speed_zone`、`route_segment_index` 和 `near_obstacle_start_m`，使独立验收能复算实际预瞄距离。故障注入的 0 m 预瞄会被拒绝。
- `clean_lead_m` 决定到达垃圾前提前开启清扫机构的距离；它沿该目标的整条折线尾部累计，而不是只在最后一条直线截取。若 0.8 m 尾部跨越转弯，扫盘会在转弯前开启并保持，转弯期间的清扫功率也计入能耗。所有 `cleaning=true` drive 的速度还不得超过 `cleaning_speed_mps`。该上限必须由不同垃圾材质和干湿路面上的回收率试验确定，不能用纯路线覆盖率推定。
- 提高 `turn_cost_per_rad` 会减少急转和电机峰值，但可能拉长路线；提高 `near_obstacle_cost_per_m` 会增加安全净空。
- `route_search_mode=auto` 默认对 ≤4 个目标使用精确动态规划，更多目标退回 beam-4；`route_exact_max_targets` 可显式调整，但 `exact` 模式超过该保护值会直接拒绝，不会静默进入阶乘级搜索。`sanitation-route-search/2` 的 beam 剪枝与最终选路现在使用同一个“可执行命令能耗 + 时间权重 − 折扣清扫收益”目标，不再用仅含几何/未知区/转向启发项的 A* 搜索代价替代能耗目标。固定四目标+中央墙回归中，精确模式相对贪心将路径/估算时间/估算能耗降低 27.0%/34.9%/27.1%，相对旧 beam-4 仍降低 5.48%/1.84%/5.11%，三者均通过 0.60 m 净空和 100% 覆盖的合成验收；新增反向近目标回归证明 objective-beam 会先直行访问较远目标，避免一次不必要的 180° 往返，并在该构造的高转向能耗模型下降低超过 25%。
- 主机扩展性微基准在无障碍固定点上对 3/4/5/6/7 个目标各运行 3 次：精确搜索均值约 83/492/1410/3296/5267 ms，beam-4 约 77/408/897/1479/1930 ms；精确搜索相对 beam-4 的目标值改善为 0/9.71/9.30/9.18/4.33%。7 目标已扩大到 1320 个状态和 3345 个分支，所以默认阈值取拐点前的 4，而不是把 7 写成在线默认。它们是当前工作站 Python 算法测量，不是 S100P+千问并发数据；紧急制动始终由独立实时安全链完成。
- `time_priority_wh_per_s` 将完工时间纳入能耗目标；`target_reward_weight` 控制高置信/大面积垃圾的提前服务程度。二者都必须在相同安全净空和清扫覆盖率下调节。
- 20,000 m² 全局地图不宜作为一个高分辨率 NumPy 栅格持续重算。部署时应采用全局低分辨率路线图/SLAM 地图，加滚动车体局部高分辨率语义 costmap。
- 跨局部窗口的任务顺序由 `GlobalServiceScheduler` 处理：只聚合已确认可清扫垃圾，以 Nav2/coverage planner 提供的安全路径长度粗估行驶能耗、时间和区域收益，选择下一服务窗口。实车代价必须绑定 atlas lineage/revision、同步起点和原报告 SHA-256；开发态欧氏下界不得上车。CLI 可把选中 region 的原始 waypoint、独立验收摘要及导航/acceptance/包络 SHA 单独写成路线交接文件，避免下游改用质心直线或另一 region 的路径；该输出仍固定 `motion_authorized=false`，到窗后须从最新地图运行本节局部规划与 STOP/ACK 链，详见[全局垃圾服务区调度](GLOBAL_SERVICE_DISPATCH.md)。
- 接 Nav2 前可用 `generate_global_navigation_costs.py` 做碰撞感知开发回归；它读取 atlas 静态/动态层、分层膨胀、禁止角穿越，并默认阻断未知区。默认 `auto` 对少量区域使用逐目标 A*、多区域使用单次 Dijkstra，也可显式固定策略做等价性/性能诊断。开放未知只用于显示覆盖缺口对结果的影响，报告仍为不合格，不能用于底盘授权。
- 全局路径也不能只在自己的规划 costmap 上验收。`evaluate_global_navigation.py` 以独立真值 atlas 对每条折线流式连续采样，检查首尾、里程、目标偏移、未知 cell 和静/动态净空，并限制路径数、waypoint、采样点和真值窗口大小；目标车必须生成未放宽这些预算的合格 acceptance，并与导航报告、同一份目标车空间安全包络一起交给服务区调度器。调度器会再次把 path 的 region ID/质心绑定当前 atlas，且验收净空不得小于包络。到达局部窗口后，仍执行本节更严格的实时计划监视、STOP/ACK 和 MCU 顺序状态机。

## 实车验收

每条固定场景采用基线/候选成对运行，至少形成 10 个 pair；每个 pair 使用相同垃圾布置、障碍布置、载荷、电量区间和清扫完成定义，并交替执行 `baseline_first` 与 `candidate_first`，较少顺序至少占 40%，降低电池温度、场地变化和垃圾状态漂移造成的顺序偏差。记录清扫前后人工复核、覆盖率、漏扫/误扫、路径长度、总转角、耗时、Wh、每 100 m 急停次数和重规划次数。动态障碍测试另行报告最小停车距离、P99 停车响应和避障成功率。

路线试验输入中每个 pair 都包含唯一 `pair_id`、`session_id`、`route_id`、`capture_group_id`、`order`、`baseline` 和 `candidate`。目标车档要求至少 3 个 session、3 条路线、5 个 group；两侧每次运行分别绑定唯一原始 BMS 日志和独立安全日志，并记录相同的 `deployment_manifest_sha256`。候选运行另记录 `energy_calibration_sha256` 和实际加载的 `planner_energy_coefficients`，从而证明被比较的确实是当前实测系数与同一套四 HBM+千问部署。安全日志必须是下文 `evaluate_plan_safety.py` 产生的通过态 `sanitation-plan-acceptance/3`，且空间包络和运动档案均为 target-qualified；输入清单中的单个布尔值不能替代该日志。执行：

```powershell
python tools/analyze_route_trials.py `
  --trials data\vehicle_energy\paired_route_trials.json `
  --energy-calibration output\vehicle_energy\calibration_report.json `
  --board-acceptance output\board_run\acceptance.json `
  --output output\vehicle_energy\paired_route_report.json `
  --evidence-scope target_vehicle
```

默认门槛为：至少 10 pair、两种执行顺序较少一侧 ≥40%、两侧所有运行安全通过、所有运行垃圾覆盖率 ≥95%、任一 pair 的候选覆盖下降不超过 1 个百分点、平均耗时不增加；候选路线平均节能率及其至少 10,000 次 bootstrap 的 95% 置信下界都必须 ≥5%。每个候选运行还必须携带 `sanitation-planner-identity/1`，它绑定 `planning.py` SHA-256、完整 `PlannerConfig` 和内容 ID；所有 pair 必须完全相同，最终 `sequence` 也必须复现相同 ID。因此修改搜索模式、代价、速度、清扫提前量、门槛或算法实现后，旧节能报告自动失效。采集使用 `sequence --evidence-scope supervised_trial --supervised-trial-id ...`：它保留全部目标车感知/地图/板端/运动安全门禁，但明确不授予正式节能声明。每次运行输出带 `run_content_id` 的不可覆盖报告；pair 两侧都必须绑定各自报告及其中的计划、MCU 二进制和 planner ID。`sanitation-paired-route-trials/2` 最终绑定原始输入、20 份 BMS、20 份安全验收、20 份监督试验报告、能耗标定和板端验收；加载时重新从 BMS 积分并复算全部统计。个别特别省电的偶然样本不能掩盖大多数运行无收益。`output/route_trial_demo/` 是恒定 10% 节能的合成算术烟测，不是真车节电声明。

每次监督试验实际执行后，还必须用 `tools/build_trial_execution_receipt.py` 生成 `sanitation-supervised-trial-execution/1`。收据绑定完整 MCU ACK 原始字节流、里程计、BMS、sequence 报告和计划：所有硬件命令必须按序 completed，最终 STOP 与所有清扫 checkpoint 必须确认；里程计至少 10 点且间隔 ≤0.20 s，BMS 间隔 ≤1 s 并覆盖完整执行区间；两者使用相同 `clock_id`。实际里程相对命令误差不得超过 `max(0.20 m, 5%)`，起终点及 P95 横向误差不得超过合格安全包络中的跟踪+定位预算。配对验收因此还绑定 20 份互不复用的执行收据，并在加载时重新解析 ACK、轨迹和 BMS；只有生成过下行命令而没有完整执行的路线不能进入节能统计。

每次运行还必须用 `tools/build_cleaning_outcome.py` 从固定审计机位的清扫前/后图像、独立人工 COCO polygon 和带时区复核元数据生成 `sanitation-cleaning-outcome/1`。每个 pair 声明一个共享 `layout_id` 并由 baseline/candidate 两份收据共同绑定，两侧还必须使用同一个 `camera_pose_id`；试验操作者与复核者姓名不得相同，复核时间不得早于 after 图。每个实例必须在 `attributes.material` 中使用受控材质名；离散垃圾回收率按实例数计算，落叶回收率按 union mask 像素计算，两者同时存在时取较小值，且每种材质回收率都须 ≥95%。正式支持量为至少 10 件离散垃圾或 10,000 个落叶像素；完整路线试验还须覆盖至少 3 种材质和 2 种路面工况。加载器复核源文件哈希、标注几何、前后时序、材质切片和内容 ID 后重新计算。配对输入必须为 20 次运行各绑定不同的清扫收据；`duration_s`、`path_length_m` 和 `litter_coverage` 三个传统摘要即使存在，也会分别被执行收据的实际时段、里程计累计距离和清扫效果收据覆盖，不能靠手填数字通过门禁。审计元数据模板见 `configs/cleaning_audit_metadata_template.json`。

路线可以在下发 MCU 前对一份**独立人工标注的真值栅格**做机器验收：

```powershell
python tools/evaluate_plan_safety.py `
  --plan output/planning_cli/plan.json `
  --truth-grid data/vehicle_route_test/truth_grid.npz `
  --safety-envelope configs\spatial_safety_target_v1.json `
  --motion-profile-limits output\vehicle_motion\motion_profile_v2.json `
  --cleaning-radius 0.35 --maximum-speed 1.20 `
  --output output/planning_cli/acceptance.json
```

验收器以半个栅格分辨率对每条线段采样，分别核查相对静态/动态真值障碍的连续几何净空，并要求计划内嵌包络不小于当前验收包络；还检查路径越界、人工真值垃圾格清扫覆盖率、几何路线/JSON 摘要/MCU drive 三种里程一致性、速度上限、减速预瞄、清扫限速以及最终 `stop`。任何一项失败都返回非零退出码。`--allow-legacy-plan-without-envelope`、`--allow-legacy-speed-profile` 和 `--allow-unqualified-motion-profile` 只供旧产物或软件烟测，不能用于正式验收。

`output/planning_demo/plan_acceptance_smoke.json` 是软件同图烟测，不是独立安全证据：当前样例最小净空 0.678 m（要求 0.600 m）、垃圾格覆盖 36/36、路线伸长系数 1.043，全部检查通过。`plan_acceptance_fault_injected.json` 把允许速度人为降到 0.50 m/s，能正确拒绝包含 1.20 m/s 指令的相同计划。真正的路线验收必须由未参与规划的障碍/垃圾人工真值生成 `truth_grid.npz`；雷达/碰撞条的独立急停测试仍不可省略。

`output/dynamic_replan_demo/report.json` 是动态障碍回归：原计划在 revision 2 生成，行人证据写入后地图变为 revision 3，剩余直线路线的动态净空降到 0 m，监控器生成带 bit2 的 40 字节抢占 STOP。旧计划在更新真值上碰撞检查失败；二进制 STOP ACK 后替代路线绕开障碍，路线长 6.253 m、最小净空 0.490 m（要求 0.400 m）、垃圾覆盖 9/9 并通过全部路线检查。该演示验证状态机和几何逻辑，不是实车停车距离证据。

`output/dynamic_prediction_demo_v11/report.json` 进一步验证“当前尚未侵入、未来会横穿”的情形：行人由 `(4,-3)` 在 0.5 s 后移动到 `(4,-2.5)`，恢复速度 `(0,1)m/s`，生成 0.25–3 s 的 12 个预测圆、共 434 个动态 cell。只看当前位置时旧路线仍有效；加入预测后净空变为 0，提前进入 `STOP_PENDING` 并生成 40 字节抢占帧。ACK 后 9.488 m 替代路线通过预测图净空、9/9 垃圾覆盖、减速预瞄、清扫提前距离和三种里程验收。加入 0.953 m 制动预瞄与 0.45 m/s 清扫限速后仍生成 5 条 drive、10 个 MCU 帧，估算 13.67 s/7.535 Wh；整条替代路线均按 0.45 m/s 的对照为 21.98 s/7.615 Wh，合成模型内分别减少 37.82%/1.06%。该恒速场景只验证闭环语义，减速度、清扫效果和能耗系数尚未实车标定，也不代表真实行人轨迹预测精度。

`output/multisegment_cleaning_demo_v1/report.json` 专门验证折线路径的清扫提前量。在 1.2 m 路线上最后直线只有 0.2 m，规划器仍从前一段向后累计满 0.8 m，并在 90°/1 s 转弯中保持扫盘开启、计入增量功率。旧式故障计划只清扫最后 0.2 m，依然覆盖目标中心，却被 `cleaning_lead_distance=false` 以 0.6 m 短缺拒绝；因此正式验收不再把“路径碰到垃圾”误当成“机构已有足够工作距离”。

运动参数资格输入为 JSONL。`speed_step` 行记录 `trial_id/initial_speed_mps/target_speed_mps/command_latency_s/achieved_deceleration_mps2`；`cleaning_trial` 行记录 `trial_id/speed_setting_id/speed_mps/presented_items/collected_items/material/surface_condition`。执行 `tools/calibrate_motion_profile.py` 后，只有 `evidence_scope=target_vehicle`、至少 10 次阶跃且延迟 P95/减速度 P05 合格，并存在至少一个覆盖 6 次、100 件、3 种材质、2 种路面及完整材质×路面组合的速度档，才可能输出 `planner_limits`。该速度档的总体、每材质、每路面、每组合回收率都须 ≥95%，且分层支持量分别不低于 20/20/10 件。生产入口拒绝降低任一固定门槛，并对 `/2` 报告内容 ID、原始 JSONL SHA 和全部复算结果进行核对；独立路线验收还要求计划内嵌的报告 ID/SHA 与这份复算报告一致，并直接限制计划声明的清扫速度不得超过报告上限。在线计划监视也要求该资格，未加载合格报告时维持停车。
