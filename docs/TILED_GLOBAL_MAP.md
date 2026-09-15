# 分块全局语义地图

## 作用边界

`sanitation_vision.tiled_mapping.TiledSemanticMap` 解决的是“大面积语义图怎样低内存保存、怎样把局部视觉/雷达图提交到共同 `map` 坐标系、怎样按车位取出规划窗口”。它不估计车体位姿，也不做回环检测；正式车辆仍须由激光/视觉 SLAM、RTK/INS 或融合定位提供可靠 `map→base_link` 位姿。

题面要求建图面积 ≥20,000 m²。实现同时报告：

- `observed_area_m2`：显式观测掩膜中去重后的 cell 数 × 分辨率平方，是软件可接受的覆盖计数；
- `allocated_area_m2`：已经创建的整 tile 面积，只用于内存估算，不能用作比赛覆盖成绩；
- `observed_bounds_xy_m`：观测 cell 的外包边界，同样不能直接当覆盖面积。

正式验收还必须用独立轨迹/真值重算实际传感器视场覆盖，报告回环 ATE/RPE 和定位误差。仓库的 200×100 m Demo 是合成软件回归。

## 数据流

```mermaid
flowchart LR
    A[相机/雷达局部图] --> B[有效视场 observed_mask]
    C[SLAM map 位姿] --> A
    A --> D[TiledSemanticMap]
    B --> D
    D --> E[20 m 稀疏 tiles]
    E --> F[按车位提取 40 m 窗口]
    F --> G[现有 EnergyAwarePlanner]
    G --> H[MCU 动作与 STOP/ACK]
    H -->|清扫完成快照| D
```

局部源图与 atlas 必须使用同一分辨率、占用/确认/TTL 参数，而且源图原点必须对齐全局 cell lattice。每次提交必须给全局唯一的非空 `source_id`。该 ID 是窗口提交的幂等键；系统另以源图的 `lineage_id + revision + coverage_revision + 所有层内容 + observed_mask` 生成指纹。同一 `source_id` 完全重放会拒绝，同一 ID 对应不同内容会作为历史篡改拒绝。不同滚动窗口可以合法出现相同的局部 revision 数字，因此不能仅用 revision 当全局唯一键。

## 更新语义

一次提交只处理 `observed_mask=True` 的 cell：

- 这些 cell 的静态、动态、预测、候选垃圾、可清扫垃圾和时间/确认状态由最新局部快照替换；因此新视场可以合法清除旧障碍；
- `observed_mask=False` 的零值不会覆盖 atlas；车辆离开局部窗口不会误清历史证据；
- 在线录像由 `advance_time(timestamp_s)` 统一推进地图时间并衰减不活跃 tile；底层 `decay_dynamic(elapsed_s)` 仍可用于无绝对时间的单次测试。候选垃圾用 `prune_candidate_litter(timestamp_s)` 执行 TTL；
- 从 atlas 提取窗口、收到合法 MCU 清扫 ACK 后，可在窗口图执行 `mark_litter_cleaned()`，再连同原窗口 `observed_mask` 提交回 atlas；全局 `cleaning_commit_ids` 随后进入任何窗口，防止跨区域重放 ACK。

显式传入传感器视场掩膜最可靠。未传时 `infer_observed_mask()` 只能从非零 log-odds、命中数和有限时间戳推断；旧格式中“确实看见但概率恰好回到中性”的 cell 无法从全零数组恢复，因此不能据此做正式覆盖统计。

Atlas 另保存单调 `timestamp_s`。`advance_time()` 会先验证所有 tile 的短期证据时间均不晚于请求时间，再按真实秒数衰减不活跃 tile 的测量动态层、清除单帧预测层，并全局删除超时候选垃圾和未确认垃圾；任一时间倒退会在修改前整体拒绝。达到确认次数的垃圾仍保留到合法清扫 ACK，静态障碍仍只按可见 miss 生命周期删除。旧 checkpoint 若含动态状态却没有地图时间，也会失败关闭，因为无法安全推断该障碍已经老化多久。仅有静态/垃圾内容的旧 checkpoint 可以在首次继续时建立时间基准。

## 最小代码接法

```python
from sanitation_vision.tiled_mapping import TiledSemanticMap
from sanitation_vision.planning import EnergyAwarePlanner

atlas = TiledSemanticMap(tile_size_m=20.0, grid_template=local_grid.config)
atlas.ingest_local_grid(
    local_grid,
    observed_mask=current_sensor_footprint,
    source_id="camera-1700000000123456789",
)
atlas.save("map_checkpoints/atlas_revision_000001")

window = atlas.extract_window((pose.x_m, pose.y_m), width_m=40.0, height_m=40.0)
planner = EnergyAwarePlanner(window.grid, planner_config)
plan = planner.plan(pose)
```

CLI 已把同样逻辑接入 `sequence`：

```powershell
& $python -m sanitation_vision.cli sequence `
  --manifest data/demo/tiled_sequence_smoke.json `
  --camera configs/camera_example.json `
  --output output/rolling_tiled_sequence_demo_v5 `
  --global-map-output output/rolling_tiled_sequence_demo_v5_atlas `
  --local-map-size 20 `
  --global-map-tile-size 10 `
  --global-map-roll-margin 4 `
  --predict-dynamic-obstacles `
  --allow-unqualified-motion-profile
```

读取已有地图时同时传 `--global-map-input` 和一个不同的全新 `--global-map-output`。输入 atlas 的分辨率、障碍概率、确认次数、TTL 等语义参数必须与本次 CLI 完全一致；不允许静默重采样或改变生命周期。录像的绝对相机时间必须不早于 atlas 时间。最终 `grid.npz` 与 `plan.json` 都绑定 atlas lineage/revision，而不是某个已经滚走的临时窗口。

持久化目录的 `manifest.json` 保存 atlas lineage/revision、语义配置、覆盖统计、提交历史以及每个 `.npz/.npy` 的相对路径、字节数和 SHA-256。保存拒绝覆盖非空目录，建议使用单调 revision 目录并在上层以原子指针发布最新完整 checkpoint。加载会验证路径不得逃逸目录、字节数、哈希、tile 坐标/配置/历史身份和覆盖汇总。

## 软件回归

```powershell
& $python tools/create_tiled_global_map_demo.py `
  --output output/tiled_global_map_demo_v5
& $python -m pytest -q tests/test_tiled_mapping.py
```

V5 产物：

- 200×100 m、0.2 m/cell，500,000 个实际观测 cell，恰好 20,000 m²；
- 50 个 20×20 m tile；NumPy 层 34.5 MB，压缩 atlas 约 0.81 MB；
- 40×40 m 局部窗口保留全局 lineage/revision，1 个确认垃圾形成路线，黄色候选不进入路线；
- 保存后逐哈希重载通过；单元测试另覆盖负坐标/跨 tile、最新可见清除、未观测不清除、历史重放/篡改、清扫 ACK 回写、候选 TTL 事务和损坏文件拒绝。

上述耗时和容量来自当前工作站的一次 synthetic 运行，不等于 S100P+千问并发测量。上车需要把 atlas 提交/窗口提取/规划纳入 A–E 板端 JSONL，记录 CPU、内存、磁盘增长和 P99 延迟。

## ROS 2 / TROS 集成建议

- SLAM 输出的静态底图作为全局导航基础；`TiledSemanticMap` 的静态视觉/雷达层作为可更新障碍层，不覆盖禁行边界和人工地理围栏。
- 当前窗口的静态/动态层转换为 `nav_msgs/OccupancyGrid` 或 costmap layer；动态预测层保持更短 TTL 和更大安全膨胀。
- 候选垃圾层只用于 UI/复核，禁止进入 coverage planner；三门验证后的可清扫层进入目标队列。
- 全局长距离任务由 `GlobalServiceScheduler` 枚举确认垃圾区，并以 Nav2/coverage planner 提供的、绑定 atlas revision 与精确起点的安全路径代价选择服务窗口；仓库现有朝向 A* 只负责窗口内路线。开发态欧氏下界不检查障碍且不能授权运动，详见[全局垃圾服务区调度](GLOBAL_SERVICE_DISPATCH.md)。
- 在 Nav2 接入前，`AtlasGridNavigationPlanner` 可以直接读取 atlas 做低频八邻域绕障回归，默认未知阻断且报告固定不合格。它用于发现覆盖断裂和障碍通道问题，不能升级为 `target_vehicle` 路径证据。
- 地图切换必须携带 atlas lineage/revision。新障碍或清扫提交改变 revision 后，在线计划监控先抢占 STOP、等待停车 ACK，再从最新同步位姿重新提取窗口和规划。
- 当前全局 atlas 负责持久保存所有区域，但 `EnergyAwarePlanner` 仍只规划车辆当前局部窗口。全局调度报告始终 `motion_authorized=false`；Nav2 到达服务窗后还必须按最新 revision 重取语义图并通过本地规划器、独立安全链和 MCU ACK，不能把任务排序误称为可执行的百万 cell 全局路线优化。

## 仍需实车完成

1. 接入确定的 SLAM/RTK/INS，定义 `map/odom/base_link/camera` TF 和时间同步误差门槛。
2. 由相机地面视场、雷达可见区及遮挡计算每帧 `observed_mask`，不得用整块局部矩形代替。
3. 在 ≥20,000 m² 实际路线验证去重覆盖、回环 ATE/RPE、≤50 mm 定位指标、障碍 IoU/F1、动态退出时间和幽灵率。
4. 做 2 h 以上地图 checkpoint/恢复、磁盘满、断电中断、坏 tile 和版本回滚故障注入。
5. 在 S100P 同时运行确切千问模型时测 atlas 常驻内存、局部提取/融合/规划 P50/P95/P99；不满足预算时优先降低全局语义分辨率、采用磁盘 lazy tile cache，而不能降低安全障碍分支频率。
