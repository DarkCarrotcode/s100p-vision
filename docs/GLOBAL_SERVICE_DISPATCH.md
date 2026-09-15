# 全局垃圾服务区调度

## 解决的问题与边界

`TiledSemanticMap` 可以长期保存车辆已经离开的区域，但局部 `EnergyAwarePlanner` 只应处理车体附近的稠密窗口。`GlobalServiceScheduler` 在两者之间增加一级低频任务调度：从整个 atlas 提取**已经达到确认次数的可清扫垃圾连通区**，依据全局导航器给出的可达路径代价选择下一服务窗口，再交给 Nav2 和现有局部安全规划器执行。

这一级只作任务选择，绝不直接授权底盘运动。每份 `sanitation-global-service-dispatch/1` 报告固定包含 `motion_authorized=false`。完整链路是：

```mermaid
flowchart LR
    A[全局 tiled atlas] --> B[确认垃圾八邻域聚类]
    B --> C[稳定 region_id/面积/得分/质心]
    D[Nav2 或全局 coverage planner] --> E[逐区域安全路径代价]
    C --> F[GlobalServiceScheduler]
    E --> F
    F --> G[选中服务窗口]
    G --> H[Nav2 导航到窗口]
    H --> I[提取最新局部语义图]
    I --> J[EnergyAwarePlanner]
    J --> K[STOP/ACK/MCU 安全状态机]
```

调度器不替代 SLAM、全局避障、局部动态避障、独立急停或 MCU ACK。它也不把候选垃圾当任务：`candidate_litter_*` 层和未达到 `minimum_litter_observations` 的垃圾格完全排除。

## 全局垃圾区域

`TiledSemanticMap.confirmed_litter_regions()` 只访问稀疏 atlas 中达到分数和确认次数门槛的 cell，并在 tile 边界之间执行八邻域连通。每个区域报告：

- 稳定 `region_id`：由 atlas lineage 和该区域全部全局 cell 坐标计算；
- 得分加权质心、峰值位置、世界坐标边界；
- cell 数、面积、累计/峰值分数、最大命中数及最新垃圾 revision。

确认垃圾会跨滚窗保留到合法清扫完成 ACK。若新观测、晋升或清扫提交改变 cell 集合，region ID 可以改变；因此任何全局导航代价都必须绑定**同一 atlas lineage/revision**，不能跨 revision 复用。

## 开发态演示

没有全局导航器时，只有显式 `--allow-euclidean-development` 才允许用直线距离下界做确定性软件烟测：

```powershell
& $python tools/dispatch_global_litter.py `
  --atlas output/rolling_tiled_sequence_demo_v5_atlas `
  --pose-x 20.5 --pose-y 0.0 `
  --allow-euclidean-development `
  --local-window-size 20 `
  --output output/global_litter_dispatch_demo_v2/dispatch.json `
  --window-output output/global_litter_dispatch_demo_v2/window
```

当前合成产物含 2 个已确认区域，二者都可用开发态距离估算；调度器选择质心约 `(22.55, 0.90)` 的近区域，估算路程 2.239 m、行驶能耗 1.679 Wh，并提取 `[12.5,-9.1,32.5,10.9]` 的 20×20 m 窗口。报告与窗口三份产物均带 SHA-256，完整内容计算的 `decision_id` 已通过复验。该结果使用合成位姿、检测和占位能耗系数，只证明接口与排序逻辑。

直线距离没有检查墙体、禁行区、坡度或动态障碍，不能作为生产路径，也不能把报告中的区域选择转成 MCU 命令。

### 读取 atlas 的碰撞感知开发规划器

为了在接入 Nav2 前验证完整协议，仓库另提供 `AtlasGridNavigationPlanner`。它从 atlas 提取覆盖起点和全部确认垃圾区域的最小窗口；`search_strategy=auto` 在区域不超过 4 个时逐区域运行带欧氏可采纳启发式的 A*，更多区域改用一次多目标 Dijkstra。A* 的总扩展预算在剩余区域间公平分配，避免一个不可达区域耗尽预算、饿死其他目标。两种策略都具有以下约束：

- 静态和动态障碍使用不同净空膨胀；
- 斜向移动禁止从两个相邻障碍角之间穿过；
- 窗口边缘保留至少一个最大膨胀宽度的阻断 halo，不能利用窗口外缺失的障碍上下文；
- 默认 `unknown_policy=blocked`，未知 cell 不可通行；
- 搜索 cell/扩展数都有硬上限，耗尽时明确返回 `search_truncated`，不会伪装成已验证不可达；
- 每条路径保存几何长度、带近障碍/未知惩罚的搜索代价、终点、完整 waypoint 和状态；
- 报告完整内容计算 `report_id`，修改路径或代价后身份校验失败；
- provenance 始终是 `qualified=false/evidence_scope=development/paths_safety_validated=false`。

保守运行：

```powershell
& $python tools/generate_global_navigation_costs.py `
  --atlas output/rolling_tiled_sequence_demo_v5_atlas `
  --pose-x 20.5 --pose-y 0.0 `
  --output output/global_atlas_navigation_demo_v6/costs_conservative.json `
  --render output/global_atlas_navigation_demo_v6/paths_conservative.png
```

最新 rolling atlas 只有零散相机视场，而且两个垃圾附近仍有动态膨胀区。默认未知阻断和 0.5 m 到区容差下，两个区域均返回 `no_safe_goal_candidates`，没有产生路线。这是预期的失败关闭结果。

只有调试覆盖层时，才可显式允许未知区并增加服务窗口进入容差：

```powershell
& $python tools/generate_global_navigation_costs.py `
  --atlas output/rolling_tiled_sequence_demo_v5_atlas `
  --pose-x 20.5 --pose-y 0.0 `
  --allow-unknown-development --goal-tolerance 2.0 `
  --output output/global_atlas_navigation_demo_v6/costs_unknown_allowed.json `
  --render output/global_atlas_navigation_demo_v6/paths_unknown_allowed.png
```

这次自动 A* 共扩展 3,854 个 cell，生成到两个区域的 18.091/2.291 m 保守报告代价；未知区会施加高惩罚，但仍不具备安全资格。把该报告传给 `dispatch_global_litter.py` 后仍选择近区，估算行驶能耗 1.719 Wh，并继续保持 `motion_authorized=false`。

`output/global_atlas_navigation_demo_v8/` 进一步用 `--route-output` 从上述两条路线中只交接被选中的 4-waypoint、2.291 m 路线。route handoff ID `f378048a3eaf85e2`、dispatch ID `b4bdf5756063d1f3`、路线文件 SHA 和 atlas manifest SHA 均可复算；由于源报告允许未知区且是开发 A*，资格与运动许可仍均为 false。

在完整观测的 200×100 m 合成 atlas 上，从 `(5.1,5.1)` 到 `(104.1,51.1)` 附近目标的保守路径会绕开膨胀静态障碍：窗口 131,826 cells、报告路径 118.018 m。自动 A* 扩展 71,019 cells、当前工作站核心规划约 548.7 ms；强制 Dijkstra 扩展 122,497 cells、约 757.1 ms。两者路径代价完全一致，A* 将扩展数和时间分别降低约 42.0%/27.5%。窗口层和搜索层 NumPy payload 仍约 9.23/3.82 MB，未包含 Python heap 和优先队列。它证明软件可在低频任务层工作，不是 S100P+千问的实时或功耗结果。

## 实车导航代价输入

生产运行必须去掉 `--allow-euclidean-development`，传入由目标车全局导航器生成的不可覆盖 JSON：

```json
{
  "schema": "sanitation-global-navigation-costs/1",
  "identity_schema": "sanitation-global-navigation-costs-identity/1",
  "report_id": "由报告完整内容计算的16位十六进制ID",
  "atlas_lineage_id": "地图谱系 ID",
  "atlas_revision": 12,
  "start_xy_m": [20.5, 0.0],
  "costs_m": {
    "区域 ID 1": 5.31,
    "区域 ID 2": null
  },
  "provenance": {
    "qualified": true,
    "evidence_scope": "target_vehicle",
    "planner": "nav2-smac-hybrid/具体配置版本"
  }
}
```

全局规划器不能用自己的声明证明自己的路径安全。路径报告生成后，先使用独立测绘/激光雷达真值 atlas 验收：

```json
{
  "schema": "sanitation-global-navigation-truth/1",
  "evidence_scope": "target_vehicle",
  "qualified": true,
  "independent_of_planning_map": true,
  "coordinate_frame": "map",
  "source": "独立测绘或雷达真值来源/版本",
  "artifact_sha256": "真值atlas manifest.json的SHA-256"
}
```

```powershell
& $python tools/evaluate_global_navigation.py `
  --navigation-report nav_reports/revision_000012_pose_20p5_0.json `
  --truth-atlas truth/navigation_revision_000012 `
  --truth-provenance truth/navigation_revision_000012_provenance.json `
  --evidence-scope target_vehicle `
  --required-static-clearance 0.60 `
  --required-dynamic-clearance 1.00 `
  --output nav_reports/revision_000012_pose_20p5_0.acceptance.json
```

验收器按不大于半个真值 cell 的间距流式采样每条折线，重新检查路径首尾、报告里程、到目标偏移、真值覆盖、静态净空和动态净空，不再把整条路径展开成驻留列表。默认最多验收 100 条路径、每条 10,000 个 waypoint、合计 50,000 个 waypoint、每条 100,000 个采样点、合计 250,000 个采样点及 2,500,000 个真值窗口 cell；CLI 可收紧这些值，目标车收据不得高于默认上限。正式模式还要求：规划器和真值均为目标车合格来源；真值 atlas 与规划 atlas 的 lineage/manifest 不同；真值 provenance 文件与 artifact 哈希匹配；导航/真值地图时间差不超过 50 ms；搜索未截断；至少有一条可达路径实际完成验收。相同地图只能运行 development smoke，永远不能取得目标车资格。

只有合格 acceptance 收据存在后才执行调度：

```powershell
& $python tools/dispatch_global_litter.py `
  --atlas map_checkpoints/atlas_revision_000012 `
  --pose-x 20.5 --pose-y 0.0 `
  --navigation-costs nav_reports/revision_000012_pose_20p5_0.json `
  --navigation-acceptance nav_reports/revision_000012_pose_20p5_0.acceptance.json `
  --safety-envelope deployment/spatial_safety_envelope.json `
  --evidence-scope target_vehicle `
  --output dispatch_reports/revision_000012.json `
  --route-output dispatch_reports/revision_000012.route.json `
  --window-output service_windows/revision_000012
```

`costs_m` 的值应是从该精确起点到区域质心的可执行路径长度；不可达或尚未求解写 `null`。工具会把输入文件 SHA-256 加入 provenance。实车级调度还强制验证：

- 报告 schema、atlas lineage/revision 与当前 atlas 完全一致；
- 当前 identity schema 和完整内容 `report_id` 校验通过；
- `start_xy_m` 与命令行当前同步位姿在 1 µm 数值容差内一致；
- 规划器本身 `qualified=true`、`evidence_scope=target_vehicle`；
- 非空规划器名称和小写 64 位原始报告 SHA-256；
- acceptance 的完整内容 ID、文件 SHA-256、`passed=true` 和 `qualified_for_target_vehicle=true`，且收据精确绑定本导航报告 ID/SHA、地图 lineage/revision 及全部路径；
- acceptance 内部所有目标车证据位必须一致为真，且必须显式携带不高于内建目标端上限的路径/采样/真值窗口资源预算；
- 当前 `sanitation-spatial-safety-envelope/1` 必须具备目标车资格，acceptance 实际检查的静态/动态净空均不得小于包络要求；包络文件及两项净空也写入调度 provenance；
- 没有旧/未知 region ID，每条路径声明的区域质心与当前 atlas 从该 ID 重算的质心在 1 µm 容差内一致，所有数值有限且非负；
- 路径长度不能比到目标质心的欧氏下界少一个栅格对角线以上。

任一绑定不符都在选择服务区前失败。地图发生新障碍、垃圾变化或清扫 ACK 后 revision 会改变，必须停止旧调度、用最新同步位姿重新运行全局导航，再生成新的代价报告。

SHA-256 和内容 ID 提供的是完整性、版本绑定与防误用，不等于签名授权；能够改写报告的人仍可重算哈希。量产系统必须把地图、真值 provenance、acceptance 和安全包络放入受权限控制的发布流水线，必要时再由设备证书/安全启动链签名验证，不能让普通运行进程自行把 `qualified` 改为 true。

## 排序目标

对每个可达区域计算：

`J = d·E_drive + λ_time·d/v - λ_reward·log(1 + litter_score)`

其中 `d` 是外部全局导航路径长度；调度器优先选择 `J` 最小者。该模型只用于低频服务区排序，未计入转向、坡度、清扫机构或真实交通等待，因此量产系数必须由 BMS/路线试验标定。区域内的真实转向、局部谨慎速度、清扫提前量和动态障碍仍由最新局部图上的 `EnergyAwarePlanner` 计算。

## 输出与执行门禁

`dispatch.json` 记录地图身份、起点、全部 navigation provenance、配置、可达/不可达区域、排序、所选窗口和完整内容身份。若指定 `--route-output`，会把选中区域的原始 path、独立 acceptance 路径摘要、atlas manifest/导航/acceptance/安全包络 SHA-256 及资源资格写成 `sanitation-global-route-handoff/1`；其独立 `route_handoff_id` 和调度 `decision_id` 都覆盖完整内容。该文件仍为候选路径交接，不是底盘运动许可，字段固定 `motion_authorized=false`。若指定 `--window-output`，同时保存：

- `grid.npz`：保持 atlas lineage/revision 的局部语义图；
- `observed_mask.npy`：真实已观测范围；
- `occupancy.png`：人工复核图。

推荐执行状态机：

1. 在静止或安全运行状态获取同一时刻的 atlas revision 与 `map→base_link` 位姿；
2. 全局导航器对当前 confirmed region catalog 求路径，并产生绑定报告；
3. 以同步、不同 lineage 的独立真值 atlas 连续采样验收路径，生成不可覆盖 acceptance 收据；
4. 调度器同时验证导航报告和 acceptance 后选择服务窗口，并只把该 region 对应的原始 waypoint 写入路线交接文件，仍不授权运动；
5. Nav2 校验路线交接 ID/三份上游 SHA 后跟踪已验证全局路径进入窗口，期间新障碍触发独立停车/重规划；
6. 到达后从**最新 revision** 重取局部窗，运行局部安全规划和 MCU STOP/ACK 链；
7. 清扫完成 ACK 提交新 atlas revision，再重新枚举全局区域。

严禁直接把 `selected_region.centroid_xy_m` 当直线底盘目标，也严禁从开发态报告生成电机动作。

## 测试覆盖与待完成项

自动化测试覆盖跨 tile 区域合并、候选/未确认垃圾排除、能耗排序、不可达区域、旧 region ID、低于欧氏下界的伪造代价、目标车 provenance、起点/哈希绑定、决策内容篡改和无目标情况。

Atlas 栅格开发规划器另覆盖已知墙缺口绕行、封闭墙不可达、默认未知阻断、显式未知惩罚、障碍/未知起点拒绝、窗口/搜索预算、路径报告身份篡改，以及生成代价到服务区调度的端到端衔接。

独立验收器覆盖同图 smoke 不升级资格、真值隐藏障碍、真值未知带、路径长度重新计算内容 ID 后的篡改、路径/waypoint/采样/真值窗口预算、目标车独立来源/不同 lineage/时间同步门禁和验收内容身份；目标车调度还拒绝缺失 acceptance/安全包络、验收净空小于当前包络、内部证据位矛盾、超额或缺失资源预算，以及路径质心与当前 atlas 不一致。`output/global_navigation_acceptance_demo_v5/` 中，同图路线流式采样 1,354 点并以 0.846 m 最低静态净空通过软件 smoke，实际真值窗口 141,246 cell；只在真值中加入一道墙后，同一路径出现 34 个静态净空违规、最低净空 0 m，被明确拒绝。该故障注入仍是 synthetic，不是实车真值成绩。

仍需在目标车上完成 Nav2/SLAM 接线、跨区路径真值安全验收、地图 revision 变化时的抢占测试、长距离 BMS 能耗标定、2 h checkpoint/恢复，以及 S100P+确切千问模型的 CPU/内存/磁盘/P99 联合测量。
