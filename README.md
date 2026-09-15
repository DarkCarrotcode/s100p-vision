# 无人清扫环卫车视觉基线

本仓库给出一个面向 RDK S100/S100P 的可落地视觉基线，覆盖两条链路：

用户指定题面中的逐项门槛、现有证据和未完成项见 [DG-202604 要求追踪](docs/DG_202604_REQUIREMENTS_TRACEABILITY.md)。当前工程是可运行算法基线，不等于已经通过整车 ≥95% 识别、≥20,000 m² 建图、≤50 mm 定位、≥3,500 m²/h 清扫或 S100P+千问并发验收。

1. **垃圾识别与精确标注**：推荐 `YOLO11n-seg / YOLOv8n-seg`，输出类别、置信度、框和实例掩膜；首版类别合并为 `leaf`、`plastic`、`paper`、`metal_glass`、`organic`、`bulky_other`，降低长尾类别对召回率的伤害。未证明“位于可通行地面、尺寸/材质可被扫盘处理且无危险”的公开数据预测只进入 `candidate_*` 候选层，不直接成为清扫目标。
2. **障碍物局部建模**：检测结果的落地点经相机地面投影转换到车体坐标，再结合里程计位姿写入静态/动态概率栅格；动态层自动衰减。静态障碍单帧立即保守阻断；若未获第二帧确认，超过 1 秒后还需三张不同时间戳的新有效地面视场均覆盖该 cell、且没有被当前静态/动态前景遮挡并均未检出，才撤销临时占据；两帧确认后持久保留。历史空闲射线不能抵消当前障碍端点，其他视觉射线也不能提前侵蚀已有静态候选。垃圾层采用“1 秒内两次确认、确认后保留至清扫 ACK”的生命周期，供清扫规划而非避障使用。
3. **分块全局语义地图**：`TiledSemanticMap` 将局部图按固定世界坐标格网写入稀疏 tile，并按车辆位置只提取规划所需的稠密窗口。提交使用显式观测掩膜；本次真正看见的 cell 才能替换旧状态，未观测零值不会清除旧障碍。地图目录逐 tile 绑定 SHA-256、全局 lineage/revision、调用方唯一 `source_id`、来源局部图指纹和实际观测面积；“已分配面积”与“已观测面积”分别报告。

核心原则是把 BPU 留给检测/分割和千问小模型，把几何投影、跟踪与栅格融合放在 CPU。S100P 具备 128 TOPS BPU 和 24 GB 内存，nano 级视觉模型适合作为起点；是否满足预算仍需实测与千问并发后的 BPU 核心、DDR 带宽、温度和端到端 P99 延迟。

```mermaid
flowchart LR
    A[相机 NV12] --> B[垃圾检测/分割]
    A --> C[障碍检测/深度]
    B --> D[接地点/掩膜投影]
    C --> D
    E[里程计 IMU GNSS SLAM] --> D
    D --> F[静态/动态占据栅格]
    D --> G0[限时候选垃圾层]
    G0 -->|表面/容量/危险三门通过| G[可清扫垃圾层]
    F --> H[障碍膨胀与朝向 A*]
    G --> H
    H --> I[直行/转向/清扫动作]
    J[雷达/超声/碰撞条急停] --> K[独立安全控制]
    I --> K
    K --> L[MCU]
```

## 已实现

- 纯 NumPy/Pillow 的相机地面投影、概率占据栅格、动态障碍衰减和垃圾热力层；`leaf` 实例 mask 的完整地面轮廓会投影并填充为落叶区域。可能竖起的障碍 polygon 只提取逐列最低轮廓作为有序多点接地带，避免把车辆/行人立面错误铺到地面；只有框时保持左—中—右三点兼容。所有相邻接地点连成连续占据带，不留下可被 A* 穿过的离散缝隙。
- 稀疏分块全局语义地图：20 m tile 可保存/完整性重载、跨正负坐标索引、按最新明确视场替换、候选垃圾 TTL、清扫 ACK 全局防重放，并提取保持全局 lineage/revision 的 40 m 局部规划窗口。`output/tiled_global_map_demo_v5/` 的合成弓字巡检覆盖 200×100 m、实际计数 20,000 m²；这只证明软件容量，不是实车 SLAM/定位达标证据。
- 全局垃圾服务区调度：跨 tile 聚合已确认可清扫垃圾，稳定记录区域面积/得分/质心，并以绑定 atlas revision、精确起点和报告 SHA-256 的 Nav2 路径代价选择下一局部窗口；可另存只包含被选中原始 waypoint、独立验收摘要，以及 atlas manifest/导航/acceptance/安全包络四份上游 SHA 的 `sanitation-global-route-handoff/1`，避免下游误取路径或把质心当直线目标。候选层永不进入目标目录；欧氏距离仅可显式用于开发烟测；调度及路线交接均固定 `motion_authorized=false`，必须经过 Nav2 实时跟踪监控和最新局部安全规划后才可进入 MCU 状态机。
- Atlas 碰撞感知开发路径：区域不超过 4 个时自动用逐目标 A*，更多区域切换为一次多目标 Dijkstra；两者都按静态/动态不同净空膨胀、禁止斜穿障碍角、限制窗口与总扩展规模，并默认把未知区阻断。显式允许未知仍只生成 `qualified=false` 的开发报告，不能替代 Nav2。
- 全局路径独立验收：用与规划图不同 lineage/manifest、≤50 ms 时间同步的测绘/雷达真值 atlas 流式连续采样所有路径，复算静/动态净空、未知覆盖、首尾和里程；路径数、单/总 waypoint、单/总采样点和真值窗口 cell 均有目标端硬上限，避免异常报告耗尽与千问共享的 CPU/内存。目标车调度还会把每个 path 的 region ID/质心重新绑定当前 atlas，并必须同时提供合格 acceptance 收据；相同地图只可做 smoke，永不升级实车资格。
- 统一检测数据结构，支持 Mock/JSON 回放；可选接入 Ultralytics 训练与推理。
- COCO/TACO 到 YOLO 检测或分割格式的转换，按采集批次分组切分，避免相邻帧泄漏。
- IoU 匹配评估工具，输出 Precision、Recall、F1、TP/FP/FN；不会用含糊的“accuracy”掩盖漏检。
- 可运行的合成场景 Demo、JSON 地图产物和测试用例。
- 带车体膨胀、近障碍惩罚、垃圾簇收益和朝向代价的清扫路径规划，并生成直行/转向/清扫 MCU 基础动作；命令行默认在不超过 4 个服务目标时以动态规划精确比较缓存 A* 腿组合，更多目标自动退回 beam-4，在路径/时间/估算能耗与 CPU 规划开销之间调节。
- 大面积连通落叶区按扫盘有效半径拆成多个覆盖目标，不会只访问叶堆质心一次。
- 时间序列回放：将多帧检测和里程计融合为持久地图，再从最新车位自动生成清扫路线。
- 比赛指标拆解、算法选型、数据闭环和 S100P 量化部署说明。
- TACO+RoLID 等量联合训练、跨域最差域选模与统一阈值冻结；同时准备了官方 D-Robotics 六输出检测头 ONNX 和 40 张双域 PTQ 校准图。
- pLitterStreet 四类安全预训练链：以 302 个采集序列原子切分，validation/test 固定为每组一帧；V2 仅在 226 个训练组内为稀有类增加确定性样本，形成 774/46/30 图的 train/val/test。`Plastic/Pile/Face mask` 只映射为候选垃圾，`Trash bin` 映射为静态障碍。YOLO11n 仅在 validation 逐类选出 epoch46，公开 test 只做一次诊断；同时导出并验证 4 类 S100P 六输出浮点 ONNX。候选层默认 5 秒过期，规划器完全忽略它，只有哈希绑定的可通行表面、清扫容量、危险清除三道证据全部通过才允许晋升。
- SEARCH→APPROACH 近场级联：没有近场候选时跳过分割网络；重叠 leaf mask 替换粗 litter 框，避免地图重复计数。另提供按序列隔离的 GOOSE 源类/静动态障碍实验权重、两套 S100P 十输出 ONNX、独立 PTQ 校准图与公共 mask 解码器；其中 GOOSE `leaves` 权重仅用于验证语义运行时，禁止作为环卫落叶模型。
- ROADWork 障碍候选审计链：官方标注包经 SHA-256 固定，17 个实际 COCO 类中的 11 类施工设施映射为静态障碍，警员/工人/警车/工程车 4 类映射为动态能力障碍，Bike Lane 与含糊 catch-all 忽略。GPS split 存在视频/序列交叉，因此训练入口默认改用 Pittsburgh-domain train/validation；当前以 `pghXX` 序列、视频 ID 和保守 `IMG_*` 相机卷为原子组，用可恢复 Range 抽取并全量 CRC/SHA 复核 829 张去重真实图。扩充版候选为 765 train/64 val、46/64 个来源组，冻结 validation 的文件、顺序、图像与标签 SHA 均与首版完全一致；train 内 3 组同内容异名 JPEG 已在转换前去重，跨集图像 SHA/来源组零重合。765 图训练 30 轮并按较弱类别选择 epoch21 后，总体/静态/动态 mask mAP50=0.302/0.364/0.240，动态类较首版 0.168 绝对提升 0.0724。固定 0.20 工作点下正确匹配由 285 增至 406、漏检由 698 降至 572，但未匹配预测由 240 增至 452，仍远低于安全要求。候选已导出等价通过的 S100P 十输出浮点 ONNX 与 40 张 train-only PTQ 图；HBM、INT8、实板和千问并发未执行，绝不作为目标车验证或运动放行证据。
- 推理入口分别执行垃圾/落叶/障碍的 0.11/0.03/0.20 工作点，地图入口只做不高于已启用分支门限的防御性过滤，避免低阈值安全证据被统一阈值静默丢弃。
- 障碍类别阈值是唯一接纳门：已通过冻结阈值的静态/动态接地带，单次即按地图配置写为默认 0.72 占用概率并超过规划器 0.62 阈值；检测分数只缩放间接的自由射线证据，不再把“已标注障碍”二次削弱成可通行区域。规划器启动和在线计划监控都会失败关闭不兼容的地图/规划占用阈值。0.20 分宽障碍的旧公式/新公式直穿—绕行对照见 `output/threshold_gated_obstacle_demo_v1/report.json`。
- 目标车完整验收链：按日期/路线独立采集并以来源绑定指纹事务性合并、人工四类 polygon 审核、与最终 COCO 内容哈希绑定的逐帧签核、空帧显式确认、只读 validation 的阈值冻结、不读取真值的密封 test 推理，以及垃圾/落叶 mask/障碍占据/距离/难例/空路面误报的统一严格报告；越界、退化、自交 polygon 和签核后改标会在发布前失败关闭。正式验收还要求 10 个视频组/3 个班次/3 条路线，以及四类、0–3/3–6/6–10 m 和逆光/湿地/叶堆/阴影切片各自的最低独立组数、样本量与局部性能，防止同一视频或简单样本的总体高分掩盖泛化失效。
- 独立语义地图验收 `/2`：以 pair manifest 绑定唯一配对 ID、≤50 ms 时间同步、相同坐标系、独立真值来源、逐对有效覆盖 mask 和车辆安全关键区 mask。除全图静态/动态/合并障碍及垃圾 cell 指标和双向 P95 落点误差外，行驶走廊/窄道/目标接近区还要求障碍像素 Recall≥0.98、0.20 m 容差内连通组件 Recall≥0.95，防止大墙把小锥桶漏检稀释掉。正式门槛和四个二值化阈值均不可由 CLI 改弱；同一四件套不能重复充数，安全包络会从 manifest 和逐文件 SHA 重新计算整份报告，手改指标并重算内容 ID仍不能通过。
- 动态计划监控与滚动重规划：记录地图 revision，持续检查地图/计划时效、位姿偏离和剩余路线净空；失效时用 flags bit2 的 40 字节抢占 STOP 清空 MCU 旧队列，必须等停车 ACK 后才生成替代路线。
- 动态障碍短时预测：将已做位姿补偿的行人/车辆接地点在地图坐标中跨帧关联，估计平滑速度并生成随时间扩大的概率占据走廊；外部 ByteTrack ID 可直接约束关联，无 ID 时采用类别一致的预测位置最近邻。不可能速度跳变、重复 ID 和过期轨迹被拒绝；预测证据使用每帧替换的独立临时层，只增加占据、绝不伪造自由空间，也不会跨帧饱和成“幽灵墙”，并能在行人真正进入旧路线前触发 STOP/ACK/重规划。
- 遮挡感知的静态地图生命周期：相机地面视场会扣除当前静态/动态障碍接地带向地图边界延伸的射线阴影；阴影后的旧障碍不会被误记为“可见但未检出”。相机配置还可用 `excluded_image_polygons` 固定剔除车罩、仪表台、雨刷等自车遮挡区：落在其中的检测接地点不写图，该区投影也不作为清除旧障碍的自由视场。视觉自由射线只更新从未建立静态候选的 cell；当前静态/动态端点先清除旧空闲先验再写占据，保证新出现障碍单帧立即进入规划阻断。
- BMS 能耗标定与成对路线验收：目标车档只从逐试验哈希绑定的原始功率/电压电流日志积分，拟合非负直行、转向、空闲和清扫增量系数，并在独立 session/group 验证可辨识性、MAPE/R²；节能声明要求至少 10 组顺序平衡、跨 3 session/3 路线/5 组的基线/候选实车试验，并同时通过安全、覆盖、耗时和 bootstrap 95% 节能下界门禁。
- 可执行速度包络：近障碍低速区会按 `v²` 减速距离和指令延迟向路线前方扩展，默认 `1.20→0.45 m/s` 需要 0.953 m 提前量；计划内嵌速度假设、每条 drive 的区段来源和障碍区起点，独立验收可拒绝“几何绕开但来不及减速”的指令。清扫 drive 另受经回收率试验确定的 `cleaning_speed_mps` 限制，空旷非清扫段仍可巡航。
- 在线过载安全调度：相机使用容量 1 的最新帧槽，过载覆盖旧帧而不积压；连续超时先降低近场分割，再降低垃圾 SEARCH，障碍分割频率始终保持。过期输入/结果不发布到地图，相机、障碍或位姿对齐证据超龄直接撤销运动授权。A–E 严格验收会审计帧龄、障碍龄、位姿龄、队列深度、调度模式和旧证据停车行为。
- 相机—位姿严格同步：独立里程计/SLAM 缓冲按相机采集时刻做位置线性插值和航向最短弧插值，只允许 ≤50 ms 的短时恒速外推；大采样间隔、时间范围外、非单调时间戳及不可能的速度/角速度跳变都会拒绝该帧写图。运动授权还要求最近一次相机时刻位姿对齐 ≤150 ms。
- 坡道/车身俯仰补偿：每帧可按采集时刻同步局部道路平面，在任意单位法向与高度偏移平面上批量完成垃圾 mask/障碍接地带回投；低置信、突变、过陡、大间隔或过期平面会拒绝写图，生产运行还可令平面证据超过 150 ms 直接撤销运动授权。原始 IMU 姿态单独使用无法区分“车沿坡面行驶”和“路面相对车身倾斜”，因此被明确拒绝作为道路平面来源。
- 轻量点云道路平面估计：近地车体系 3D 点先经 ROI，再用固定种子 RANSAC 排除障碍点、PCA 两次精修；只有点数/内点率、残差、前后/横向覆盖、坡度、偏移和置信度全部合格才发布平面。失败结果保留候选诊断但 `plane=null`，不会进入同步缓冲。
- 完整相机外参及独立验证：除旧版居中俯视参数外，投影器支持任意相机→车体 3×3 旋转和三轴安装位置；可用至少 8 个非共线地面控制点做平面 PnP，并用至少 4 个未参与拟合的控制点验收像素/地面误差。未过门槛时不会生成可部署相机配置。
- 可审计空间安全包络：把车体半径、工程余量、地图投影 P95、定位 P95、底盘横向跟踪 P95，以及“动态障碍运动+本车停车距离”分别记录并哈希绑定测量报告；静态与动态层按不同总净空膨胀。计划携带生成包络，在线监视和独立真值验收会拒绝缺失、篡改或小于当前要求的包络。

## 快速验证（无需深度学习依赖）

```powershell
$python = "C:\Users\22197\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
& $python tools/create_demo.py
& $python tools/create_tiled_global_map_demo.py --output output/tiled_global_map_demo_v5
& $python -m sanitation_vision.cli replay `
  --image data/demo/frame.png `
  --detections data/demo/detections.json `
  --camera configs/camera_example.json `
  --output output/demo
& $python -m unittest discover -s tests -v
```

输出包括：

- `output/demo/annotated.png`：垃圾/障碍物框和落地点标注；
- `output/demo/occupancy.png`：白色可通行、黑色静态障碍、红色动态障碍、黄色候选垃圾、绿色可清扫垃圾；
- `output/demo/map.json`：栅格元数据与观测点，便于 ROS 2/TROS 节点接入。
- `output/tiled_global_map_demo_v5/atlas/manifest.json`：50 个全局 tile、逐文件哈希、来源快照和实际观测面积；`global_coverage_overview.png` 显示弓字覆盖路线，`local_plan.png` 显示从全局图提取的 40×40 m 规划窗口。

上面的旧合成 demo 使用平地兼容模式。真实单帧调试应给 `replay/infer` 增加 `--ground-plane <合格拟合报告.json> --require-ground-plane`；真实连续运行则使用带 `ground_plane_samples` 的 `sequence --require-ground-plane`，避免坡道图片静默按平地写图。

分块地图的软件回归在 0.2 m 分辨率下记录 500,000 个观测 cell，全局 NumPy 层约 34.5 MB、压缩 tile 约 0.84 MB；延迟以最新报告内的当前工作站单次诊断为准。该诊断没有测量 Python/运行时额外内存，也不是 S100P 或千问并发结果。真实系统应由 SLAM 提供稳定 `map` 位姿，把相机/雷达有效视场作为 `observed_mask` 提交，并用实际轨迹独立计算覆盖与 ATE/RPE；接口、持久化和 ROS 2 接法见[分块全局语义地图](docs/TILED_GLOBAL_MAP.md)。

`sequence` 也可直接读取录制图像并在一次运行中完成三模型级联、逐帧标注、同步建图、动态预测、路径规划和 MCU 二进制导出。传入 `--model/--leaf-model/--obstacle-model/--thresholds/--mcu-output` 即可；每帧检测 JSON、图像/检测/模型/地图/路线/MCU 哈希和推理时间会写入 `sequence_results.json` 与 `run_report.json`。目标车模式还必须传 `--perception-acceptance` 和 `--board-acceptance`，强制绑定四类密封 test、表面密封 test、validation 阈值、当前四个 HBM、确切千问模型及 A–E 2 h 并发报告，以及相机、道路平面、空间安全包络和运动参数；最新帧不同步或任一 test/资源门未通过时都不允许用旧位姿发车。完整命令见[目标车闭环](docs/TARGET_VEHICLE_DATA_LOOP.md)。

连续路线可启用全局 rolling map。首帧从 atlas 按车位取窗，车辆接近局部边缘时先提交旧窗再取新窗，结束时保存新的不可覆盖 checkpoint；动态层按 atlas 单调时间统一衰减，旧预测不会跨区域复活，非活动区域的候选/未确认垃圾也会执行 TTL。下面的四帧 smoke 从 x=0 m 行驶到 x=20.5 m，提交两个局部窗口并从最终全局 revision 规划；产物位于 `output/rolling_tiled_sequence_demo_v5*`，它仍是合成位姿/检测，不是实车结果。

```powershell
& $python -m sanitation_vision.cli sequence `
  --manifest data/demo/tiled_sequence_smoke.json `
  --camera configs/camera_example.json `
  --output output/rolling_tiled_sequence_demo_v5 `
  --global-map-output output/rolling_tiled_sequence_demo_v5_atlas `
  --local-map-size 20 --global-map-tile-size 10 `
  --global-map-roll-margin 4 --predict-dynamic-obstacles `
  --allow-unqualified-motion-profile
```

下一段录像用 `--global-map-input <上一个 atlas>` 和一个全新的 `--global-map-output <下一 revision>` 继续；相机时间必须严格晚于 checkpoint 的 `timestamp_s`。CLI 拒绝覆盖输入或已有非空输出目录。`run_report.json` 的 `artifacts.global_map` 记录 manifest SHA-256、lineage/revision、地图时间、去重覆盖面积和每个滚窗来源指纹。

Atlas 中车辆当前窗口之外的已确认目标可用全局服务区调度器枚举和选择。下面的命令只使用开发态欧氏下界；V2 合成报告找到 2 个跨 atlas 保存的确认区域，选择距当前车位约 2.239 m 的区域并提取 20×20 m 窗口，但明确不授权运动：

```powershell
& $python tools/dispatch_global_litter.py `
  --atlas output/rolling_tiled_sequence_demo_v5_atlas `
  --pose-x 20.5 --pose-y 0.0 `
  --allow-euclidean-development --local-window-size 20 `
  --output output/global_litter_dispatch_demo_v2/dispatch.json `
  --window-output output/global_litter_dispatch_demo_v2/window
```

实车必须改传由 Nav2/全局 coverage planner 生成的 `sanitation-global-navigation-costs/1`，并用 `--evidence-scope target_vehicle`。输入会强制绑定 atlas lineage/revision、精确起点、安全验证声明、规划器名和原报告 SHA-256；地图变化后旧代价全部失效。格式、状态机和边界见[全局垃圾服务区调度](docs/GLOBAL_SERVICE_DISPATCH.md)。

正式调度还必须先运行 `tools/evaluate_global_navigation.py`，用独立真值 atlas 生成 `sanitation-global-navigation-acceptance/1`，再向 `dispatch_global_litter.py` 同时传入 `--navigation-costs`、`--navigation-acceptance` 和合格 `--safety-envelope`；acceptance 检查的净空小于当前空间安全包络、资源预算缺失/放宽，或报告中的区域质心不等于当前 atlas 目录时都会拒绝。`output/global_navigation_acceptance_demo_v5/` 的合成故障注入中，同图 smoke 流式采样 1,354 点通过但不具备实车资格；真值独有墙令旧路径产生 34 个净空违规并被拒绝。

接入 Nav2 前，可以先让开发规划器直接读取 atlas，而不是继续使用直线距离。默认未知阻断在稀疏 rolling smoke 上如实得到 0 个安全可达区；显式 `--allow-unknown-development --goal-tolerance 2` 后才得到两条开发路径。完整观测的 20,000 m² 合成图上，自动 A* 对 131,826-cell 窗口扩展 71,019 cell 并绕开已知障碍，本工作站核心规划约 549 ms；同一场景 Dijkstra 为 122,497 cell/757 ms，路径代价完全一致。均不是 S100P 并发成绩。

```powershell
& $python tools/generate_global_navigation_costs.py `
  --atlas output/rolling_tiled_sequence_demo_v5_atlas `
  --pose-x 20.5 --pose-y 0.0 `
  --output output/global_atlas_navigation_demo_v6/costs_conservative.json `
  --render output/global_atlas_navigation_demo_v6/paths_conservative.png
```

最终量化模型的 validation/test 不能沿用 `.pt` 预测。`tools/predict_vehicle_validation.py --runtime-backend s100p-hbm` 在板端对 validation 生成低底阈预测，阈值选择器会验证推理底阈没有截断扫描区间；密封 test 推理和正式验收再逐项核对阈值文件、三个 HBM 的 SHA-256、运行后端、graph 输入输出 shape/dtype/解码顺序契约和四类 validation 召回约束。

生成带障碍绕行的清扫路线与 MCU 指令：

```powershell
& $python tools/create_planning_demo.py
& $python -m sanitation_vision.cli plan `
  --grid output/planning_demo/grid.npz `
  --pose-x 0.0 --pose-y 0.0 --pose-yaw 0 `
  --allow-unqualified-safety-envelope `
  --allow-unqualified-motion-profile `
  --minimum-litter-observations 1 `
  --route-search-mode auto --route-exact-max-targets 4 `
  --route-beam-width 4 --time-priority 0.02 `
  --output output/planning_cli
& $python -m sanitation_vision.cli mcu-export `
  --plan output/planning_cli/plan.json `
  --output output/planning_cli/mcu_plan.bin
& $python tools/evaluate_plan_safety.py `
  --plan output/planning_cli/plan.json `
  --truth-grid output/planning_demo/grid.npz `
  --allow-unqualified-safety-envelope `
  --allow-unqualified-motion-profile `
  --output output/planning_cli/plan_acceptance_smoke.json
& $python -m sanitation_vision.cli clean-commit `
  --grid output/planning_demo/grid.npz `
  --plan output/planning_cli/plan.json --target-id 0 `
  --output output/planning_demo/grid_after_target0_ack.npz
```

`evaluate_plan_safety.py` 应在真实验收时读取未参与规划的人工真值栅格；上面的同图命令只用于软件烟测。它分别检查静态/动态连续几何净空、计划声明的安全包络、清扫覆盖、指令/汇总里程、速度上限和最终停车。示例包络也只展示格式，不能上车；实车包络必须由相机/地图、定位、轨迹跟踪和紧急停车报告生成。`clean-commit` 在目标车模式必须读取 MCU 的 24 字节 completed ACK 流，严格核对 CRC、plan/command/action/cleaning/order；每个软件 checkpoint 绑定此前最后一条清扫 drive，不能人工声称目标完成。目标拆分、邻目标合并和 ACK 清除统一使用连续米制 `cleaning_radius_m`：`ceil(radius/resolution)` 只限定待检查数组窗口，每个垃圾格仍按其中心到真实扫盘中心的欧氏距离判断，不能把 0.01 m 半径在 0.1 m 栅格中放大成 0.1 m。邻服务点只有全部分配垃圾格均落入本次扫盘圆才会合并收益。计划身份同时绑定目标/路线/清扫半径和地图 lineage/revision，提交输出新地图与哈希收据；同一 ACK 不能重放，且只清除计划快照已有证据，后续观察到的残余垃圾保留重规划。若确认垃圾服务点超过单轮 `maximum_targets=24`，规划器先按与 A* 相同的八连通/禁止斜穿角规则做一次连通性预检，再从可达目标中选择本批前 N 个；高分但被封闭围栏隔离的目标会进入不可达集合，不再占满批次并饿死同侧低分目标。仅在目标数超过单批上限时才运行全图预检，40×40 m、0.1 m 栅格的当前主机测量约 177 ms，非 S100P 结论。其余可达目标保存为完整 `deferred_targets`；当前批次的最终正常 STOP 收到 completed ACK 后，监督器若发现延期目标会自动进入 `REPLAN_REQUIRED` 并从 ACK 后地图启动下一批。本轮垃圾阈值和最低确认次数也绑定进 `plan_id`，所以计划后新发现或再次确认的残余证据不会被旧 ACK 清除，停车后会再次触发规划。只有延期、不可达和按冻结门槛检查的 ACK 后垃圾证据都为空时才报告 `mission_complete=true`。对于暂时不可达目标，车辆保持正常停车；只在地图产生更新、地图/位姿仍新鲜且默认 2 秒重试间隔到期时进入 `unreachable_targets_after_fresh_map_update`，此时车辆已经停稳，所以不重复发送抢占 STOP。若障碍未消失，新计划继续保守停车并等待下一次低频地图变化。删除或篡改延期项会破坏 `plan_id`。`output/cleaning_ack_demo_v1/report.json` 对合法事务与重放/乱序/异计划/CRC/篡改故障做了 synthetic 回归，但不代表实车清扫证据。生产配置要求垃圾在 1 秒内至少两帧确认：未确认的单帧证据超时清除，已确认目标即使离开视野仍保留到清扫 ACK；序列规划器拒绝把最低观测次数设得比地图确认次数更低。动态障碍则按秒而非按帧衰减，避免摄像头帧率变化导致障碍寿命变化。

`tools/create_litter_confirmation_demo.py` 提供确定性生命周期与投影抖动回归。相隔 2 秒的两个单帧误检不会被拼成目标，避免一条合成 7.0 m、5.34 Wh 的无效清扫路线；0.0/0.5 秒及时确认的目标在 100 秒后仍存在，并只在 5 帧 MCU 计划执行完成且清扫 ACK 后清除。不同帧中相差 0.35 m、原始 footprint 不重叠的同一目标可由 0.30 m cell-to-footprint 半径关联为 2 hit；相同时间戳的重复框仍只有 1 hit。报告位于 `output/litter_confirmation_demo_v2/report.json`。这些数字只验证软件语义，不能代替实车误报率或 BMS 节能数据。

`tools/create_static_confirmation_demo.py` 验证静态障碍的临时—确认生命周期：一次锥桶命中立即把占据概率升至 0.720，并让 9.050 m 基线改走 9.183 m 绕行；超过 1 秒后还需三张不同时间戳、位姿/道路平面均有效且覆盖该 cell 的新地面视场都未检出，才撤销 9 个临时 cell 并恢复基线。前两次 miss 继续阻断；cell 离开新视场也不累计 miss；当前帧重新检出会先清零 miss 再做清理判断。0/0.5 秒两帧确认的障碍在 100 秒后仍保留，并以 0.484 m 最小净空绕行。同帧重复框仍只有 1 hit，也不重复强化端点。报告位于 `output/static_confirmation_demo_v4/report.json`；视觉之外的雷达、超声、碰撞条和独立急停仍具有更高优先级。

接入 BMS 后，用 `tools/calibrate_energy_model.py --evidence-scope target_vehicle` 从独立标定/验证试验生成不可覆盖的 `sanitation-energy-calibration/2`。配对路线采集使用 `sequence --evidence-scope supervised_trial --supervised-trial-id ...`：它保留目标车感知、地图、S100P+千问和运动安全门禁，但明确不授权正式节能声明，并为每次实际计划/MCU 输出生成内容 ID。随后 `tools/analyze_route_trials.py` 把 20 次运行的 BMS、安全验收、监督试验报告、同一部署、能耗标定，以及规划实现 SHA+完整参数身份绑定为 `sanitation-paired-route-trials/2`。正式 `target_vehicle` 必须同时提供 `--energy-calibration` 与 `--route-energy-acceptance`，重新积分、拟合、复算统计和核对规划器 ID；算法或参数变化会自动使旧报告失效。详细格式见[清扫路径规划、能耗模型与 MCU 接口](docs/PLANNING_AND_MCU.md)。

监督试验生成命令后还不算“执行完成”：每次必须由 `tools/build_trial_execution_receipt.py` 将完整 MCU 上行 ACK、实际里程计和同一单调时钟的 BMS 绑定为不可覆盖执行收据。缺最后 STOP ACK、清扫位/顺序不符、实际里程或 P95 横向误差越界、BMS 未覆盖执行时间都会失败；配对分析要求 baseline/candidate 共 20 份不同收据并从原文件重算。

路线 JSON 也不能自报清扫覆盖率。每次运行须再由 `tools/build_cleaning_outcome.py` 绑定固定机位清扫前/后图、独立复核 COCO polygon 与审核元数据：离散垃圾按实例数、落叶按 mask 并集像素计算回收率，两类同时存在取较小值；每个 annotation 必须使用受控 `attributes.material`，每种材质自身也须 ≥95%，完整试验至少覆盖 3 种材质和 2 种路面工况。每个 pair 还以共享 `layout_id` 约束两侧垃圾布置，且复核者不能与试验操作者同名。配对分析要求 20 份不同收据，并用执行收据重算耗时/里程、用清扫收据重算覆盖率；手填的三个摘要字段均不能授权目标车。完整采集命令见[目标车闭环](docs/TARGET_VEHICLE_DATA_LOOP.md)。

`LatestFrameScheduler` 给板端 C++/Python 前端提供确定性的最新帧与降载语义；可用 `tools/create_runtime_overload_demo.py` 查看旧帧覆盖、三级降载、滞回恢复和证据超时停车的合成回归。该 demo 不含 S100P 推理，不应当作板端时延结果。

`PoseBuffer` 用于把独立里程计/SLAM 样本对齐到每张相机帧的采集时刻；`tools/create_pose_sync_demo.py` 演示了 1.2 m/s 车辆误用较新位姿产生的 12 cm 投影偏移、航向跨 ±180° 插值和外推拒绝。目标车数据格式与命令见[目标车闭环](docs/TARGET_VEHICLE_DATA_LOOP.md)。

`GroundPlaneBuffer` 同样按相机时刻插值局部道路平面；`tools/create_ground_plane_demo.py` 的 8° 下坡合成回归中，固定平地假设在 2–8 m 的 P95/最大落点误差为 3.689/4.044 m，而同步正确平面后只剩浮点误差。该结果只验证几何和同步代码，不代表真实路面估计器精度；上车必须由雷达/深度平面、悬架模型或 IMU 与地图/路面传感器融合提供车体系道路法向，并用 `--require-ground-plane` 禁止静默回退平地。

已有车体系 3D 点云时，可直接生成带输入哈希和质量门禁的不可覆盖报告；合格报告中的 `ground_plane_sample` 可汇入序列清单：

```powershell
& $python tools/fit_ground_plane_points.py `
  --input data/target_route/ground_points_000001.npz `
  --output output/target_route/ground_plane_000001_v1.json `
  --evidence-scope target_vehicle
```

`tools/create_ground_plane_estimation_demo.py` 在 1000 个 8° 坡面点中混入 220 个障碍离群点，合成法向误差 0.0065°、偏移误差 0.23 mm；横向覆盖仅 0.2 m 的窄样本即使残差很小也被拒绝。1220 点、128 次 RANSAC 在当前工作站的 30 次均值约 6.55 ms，这不是 S100P 性能结论。

连续回放可增加 `--predict-dynamic-obstacles` 启用地图坐标动态跟踪。`tools/create_dynamic_prediction_demo.py` 构造一名以 1 m/s 横穿的行人：其当前位置尚未侵入旧路线，预测走廊相交后监控器提前生成 40 字节抢占 STOP；ACK 后 V11 替代路线在预测图上通过净空、覆盖、减速预瞄、清扫提前距离和三种里程验收。局部速度分区仅在预测缓冲带及其制动预瞄段使用 0.45 m/s，空旷区保持 1.20 m/s，清扫段也限制为 0.45 m/s；相对整条替代路线均按谨慎速度执行，估算耗时下降 37.82%、能耗下降 1.06%，仍为 5 条 drive、10 个 MCU 帧。该场景是合成恒速回归，减速度、清扫效果和能耗系数均尚未实车标定，不代表实车行为预测或节能成绩。

`tools/create_speed_transition_demo.py` 单独验证可执行速度包络。默认参数解析需要 0.953 m 提前减速，栅格采样实际给出 1.000 m；安全计划的几何、摘要和 MCU drive 里程三者均为 9.050 m，严格验收通过。故障注入把巡航保持到近障碍区边界，只有 0 m 预瞄，虽然几何路线不变，仍被验收器明确拒绝。安全局部速度方案比全程 0.45 m/s 的合成对照估算节时 49.38%、节能 1.37%。当前 `/2` 报告位于 `output/speed_transition_demo_v3/report.json`，这些数值只证明软件语义。

`tools/create_multisegment_cleaning_demo.py` 验证清扫提前距离不会受 A* 折点截断：在 `1.0 m 直行 + 90° 转弯 + 0.2 m 末段` 中，0.8 m 清扫提前量实际分配为转弯前 0.6 m 和转弯后 0.2 m，扫盘在 1 s 原地转弯期间保持开启且该能耗被计入。故障计划只清扫最后 0.2 m，仍能得到 100% 目标中心几何覆盖，但因提前距离短缺 0.6 m 被严格拒绝。报告位于 `output/multisegment_cleaning_demo_v1/report.json`。

实车需先生成运动/清扫速度资格报告，不能直接采用示例的 0.80 m/s²、0.15 s 和 0.45 m/s：

```powershell
python tools/calibrate_motion_profile.py `
  --input data\vehicle_motion\speed_and_cleaning_trials.jsonl `
  --output output\vehicle_motion\motion_profile_v2.json `
  --evidence-scope target_vehicle
```

报告至少要求 10 次速度阶跃，使用指令延迟 P95 和实测减速度 P05；每个候选清扫速度至少 6 次、100 件垃圾、3 种材质和 2 种路面工况，并覆盖完整的“材质×路面”组合。总体、每种材质、每种路面及每个组合的回收率都必须达到 95%，且每种材质/路面/组合分别至少有 20/20/10 件，避免总体均值掩盖局部失效。生产 `plan/sequence` 使用 `--motion-profile-limits` 加载合格的 `/2` 报告；加载时重新校验不可变内容 ID、原始 JSONL 哈希并全量复算结果，手改速度上限不能取得运动资格。`--allow-unqualified-motion-profile` 仅供桌面烟测。

目标车相机去畸变后，可用 `tools/calibrate_camera_ground.py` 从实测地面控制点求完整相机→车体外参；合成格式示例见 `configs/camera_full_extrinsics_example.json` 和 `output/camera_calibration_demo/`。若画面含车罩、仪表台、雨刷或固定支架，应在 `camera_intrinsics` 中按去畸变后的像素坐标加入一个或多个 `excluded_image_polygons`；标定器会验证其边界、非退化和非自交，并原样锁入最终相机配置。只有独立验证合格时才输出可供 `replay/sequence` 直接读取的相机 JSON。

实车完成定位、路径跟踪和急停试验后，用 `tools/analyze_motion_safety_trials.py` 生成三份不可覆盖的 P95/P99 报告，再以 `tools/build_spatial_safety_envelope.py` 联合相机标定与独立地图验收结果生成唯一部署包络。完整 JSONL 字段、资格门槛和命令见[清扫路径规划、能耗模型与 MCU 接口](docs/PLANNING_AND_MCU.md)。`output/spatial_safety_demo_v2/report.json` 是 synthetic 对照：欠预算路线被拒绝，分层预算在静态走廊保持可达；不代表实车净空。

## 训练数据准备

已下载 TACO 官方 COCO 标注后，可转换为 6 类检测或分割数据：

```powershell
& $python tools/prepare_taco.py `
  --annotations data/taco_sample/annotations.json `
  --images-root data/taco_sample/images `
  --output data/taco_yolo `
  --task segment
```

转换器只引用已经存在的图片。完整 TACO 图片可使用官方 `download.py` 下载；实车数据应放在独立目录并以“采集路线/日期”为 group，最终测试集冻结且禁止参与主动学习。

RoLID-11K 全量行车记录仪数据可转换为单类车载小目标检测集：

```powershell
& $python tools/prepare_rolid.py `
  --raw data/rolid11k_raw `
  --output data/rolid11k_yolo
```

转换器会审计缺图、文件名冲突、跨划分重复和重复框。当前公开包存在 1 个 validation/test 共用帧和 2 个完全重复验证框；前者从严格 test 排除，后者去重，全部记录在 `conversion_report.json`。RoLID 只有单类框且没有空路面负样本，不能替代本车落叶 mask、难负样本和冻结测试集。

RoLID 顺序微调权重在 RoLID test mAP50=0.530，但回到 TACO test 仅 0.00464，证实严重遗忘。现已完成等量联合训练并用两个验证域的最差 mAP50-95 选中第 15 轮：独立 TACO test mAP50/mAP50-95=0.474/0.316，RoLID test=0.471/0.153。统一阈值 0.11 只由 validation 冻结；联合模型恢复了双域可用性，但仍未达到赛题 0.95，且仍缺实车落叶与空路面难负样本。

固定 0.11 工作点还在 RoLID 严格 test 的 2,373 张真实连续帧上完成序列诊断。实例 TP/FP/FN=2,360/3,245/1,828，与原固定阈值报告完全一致；正例帧命中率为 75.60%，273 段至少两帧的连续正例中有 230 段可在 3 帧窗口内形成两次场景级命中（84.25%），最坏连续漏检 18 帧。RoLID test 的 2,373 帧全部含标注垃圾，所以空帧误报率是未定义而非 0；它也没有物体 track ID，84.25% 不能解释为同一实体跟踪成功率。最坏段为护栏外草地上的远距小目标，34 个框的最大边中位数仅 27 px，并且不可直接清扫，进一步说明检测后仍必须叠加可通行表面和障碍门禁。报告与真值/预测对照位于 `output/evaluation/rolid11k_temporal_joint_fixed_011_v1/`。

现在 `sequence` 已加入逐帧可通行清扫面闸门：实例 leaf 按可见 polygon 面积、box-only 垃圾按底部接触带统计，默认至少 80% 位于二值可通行掩码才可写入 sweepable map；拒绝垃圾不会阻断同帧障碍物建图。`target_vehicle` 强制每帧提供尺寸/二值取值正确且 SHA-256 匹配的 PNG，并要求冻结目标车表面模型或雷达表面验证证据；人工公共图 polygon 永不授权运动。真实 RoLID frame1182 的护栏外垃圾得到 0/3 接触点、0% 支持并被拒绝，覆层、mask 与报告位于 `output/evaluation/rolid_frame1182_surface_gate_v1/`。

现已用真实 GOOSE label-id 掩膜训练一个可通行面开发基线：250 张/15 序列训练、32 张/8 个隔离序列验证，384×640 LR-ASPP/MobileNetV3-Large 共 3.22M 参数；冻结阈值 0.75 时原分辨率 traversable IoU=0.8332、nontraversable recall=0.9607。固定形状 ONNX 为 `models/s100p/sanitation_traversable_surface_lraspp_384x640.onnx`，12 图数值核验最大 logit 误差 `3.81e-5`，294.9 万像素仅 1 个阈值分歧。其主机适配器会核对模型/verification SHA、张量 shape/name/type 和冻结阈值，并可通过 `sequence --surface-model ... --surface-model-verification ...` 为缺少 mask 的开发帧生成 0/255 PNG 与逐帧 SHA；代码禁止它满足 `target_vehicle` 证据。

板端接口也已补齐为 `S100PHbmTraversableSurfaceModel`：按 shape 而不是名称/声明顺序唯一匹配 Y 和 UV 两平面，接受 NCHW/NHWC 单 logits 输出，拒绝未反量化整数、缺失输出和运行期 shape 漂移。目标车在线生成 mask 还会把最终 HBM 文件 SHA、validation 冻结阈值和与阈值无关的完整 runtime contract SHA 与 `traversable_surface_evidence` 逐项比较；公共 ONNX、错 HBM、错阈值或换图后沿用旧契约都会失败关闭。

目标车表面验证现已形成独立密封链：`build_surface_annotations.py` 分别生成 val/test 二值 mask 清单；`predict_surface_validation.py` 只在 val 运行最终 HBM 且不读真值；`select_surface_threshold.py` 在 IoU≥0.50、nontraversable recall≥0.95 的双约束下冻结阈值；`predict_surface_test.py` 只读取合格 validation 证据并在 test 输出哈希锁定概率；`evaluate_surface_test.py` 最后一次性揭盲，固定阈值计算 test 指标，默认还要求至少 1000 帧和 10 个独立采集组。模型、原图、分组、掩码、概率和运行契约任一变化都会拒绝；`sequence` 的目标车门禁只接受合格 test 评测，validation-only 文件不能授权运动。当前这条链仅以模拟 `hbm_runtime` 通过回归，仍没有目标车像素真值、真实 HBM 或实板性能结论。

真实跨域审计没有掩盖失败：在 RoLID frame1182 上，自动 mask 相对粗人工车道 polygon 只有 IoU=0.4067、nontraversable recall=0.8908，低于 GOOSE 源域约束；不过护栏外唯一垃圾框仍以 0/3 接触点被拒绝。预测、概率、差异覆层和哈希报告位于 `output/evaluation/rolid_frame1182_auto_surface_goose_v1/` 与 `output/evaluation/rolid_frame1182_auto_surface_audit_v1/`。这只证明开发接线和一个安全方向案例，不是目标车可通行模型资格。

完整 `sequence` 回放位于 `output/evaluation/rolid_frame1182_auto_surface_sequence_v1/`：自动生成的 1920×1080 二值 mask 被逐文件绑定，1 个垃圾进入 `surface_rejected`、0 项写入地图，运行报告明确不授权目标车运动。回放同时暴露并修复了“Pillow polygon mask 为只读视图、相机遮挡扣除时原位运算失败”的边界问题。

单图生成与审计入口：

```powershell
python tools/predict_traversable_surface.py `
  --model models\s100p\sanitation_traversable_surface_lraspp_384x640.onnx `
  --verification models\s100p\sanitation_traversable_surface_lraspp_384x640.onnx.verification.json `
  --image frame.jpg --output output\surface_prediction
```

CigWasteNet 已按固定 Git commit 完整下载并逐文件审计：2,000 张 512×512 图与 2,000 份 OBB 标签全部配对、几何合法，原 train/valid/test 为 1,508/392/100，跨 split 精确 SHA、发布者文件源键和 dHash≤2 近重复均为 0。实际标签与 README 描述存在差异：全部 2,000 个实例都是 `cig_butt`，每图恰好 1 个实例，`non_cig_butt` 为 0。40 图全分辨率覆层抽查显示它以手机/近景混凝土、沥青、泥地和草地为主，OBB 含明显矩形背景边；因此只转换成 `litter_cigarette_butt_candidate` 检测诊断集，不能称为落叶、实例 mask、目标车域或可直接清扫训练数据。

在不读取该 test 选阈值的前提下，三个既有模型使用各自早已冻结的工作点一次性评估：TACO-only（0.29）P/R/F1=0.756/0.900/0.822，TACO+RoLID（0.11）为 0.682/0.880/0.769，RoLID-only（0.25）为 0/0/0。100 个 test 目标在 640 输入下最大边中位数约 120.6 px，说明这是近景形状迁移诊断，不是车载小目标基准；该 test 已打开，禁止用于后续阈值、checkpoint 或增强选择。结构、语义、转换和比较报告分别位于 `output/dataset_semantic_audit/cigwastenet_v2/`、`output/dataset_semantic_audit/cigwastenet_semantic_alignment_v1.json`、`data/cigwastenet_litter_detection_diagnostic_v1/` 与 `output/evaluation/cigwastenet_cross_domain_v1/comparison_v1.json`。

无泄漏联合检测清单可用下列命令生成；当前实验将 TACO 和 RoLID 各重采样为 7,990 条 train 记录，并保持两个来源的 val/test 唯一：

```powershell
& $python tools/prepare_joint_yolo.py `
  --source taco=data/taco_binary_yolo `
  --source rolid=data/rolid11k_yolo `
  --output data/taco_rolid_joint --seed 42
```

当前二值垃圾候选使用 YOLO11s、640 输入和逐 epoch 保存；训练完成后必须在
TACO/RoLID 两个独立 validation 域上按“最差域优先”选择，而不能直接采用联合
validation 生成的 `best.pt`。下列流程不会读取任一 test：

```powershell
python tools/train_ultralytics.py `
  --data data/taco_rolid_joint/dataset.yaml --model yolo11s.pt `
  --project output/training --name taco_rolid_balanced_clean_yolo11s_15_v1 `
  --epochs 15 --image-size 640 --batch 16 --device 0 --workers 4 `
  --patience 15 --save-period 1 --cache none

$selection = 'output/evaluation/taco_rolid_balanced_clean_yolo11s_15_v1/checkpoint_selection_val.json'
python tools/select_cross_domain_checkpoint.py `
  --candidate-dir output/training/taco_rolid_balanced_clean_yolo11s_15_v1/weights `
  --domain taco=data/taco_binary_yolo/dataset.yaml `
  --domain rolid=data/rolid11k_yolo/dataset.yaml `
  --output $selection --image-size 640 --batch 16 --device 0

$selected = (Get-Content -Raw $selection | ConvertFrom-Json).selected_model
python tools/select_cross_domain_threshold.py `
  --model $selected `
  --domain taco=data/taco_binary_yolo `
  --domain rolid=data/rolid11k_yolo `
  --output output/evaluation/taco_rolid_balanced_clean_yolo11s_15_v1/threshold_selection_val.json `
  --image-size 640 --target-recall 0.50
```

checkpoint 报告会绑定两个 validation YAML 与所选权重的 SHA-256，并显式保持
`authorized_for_autonomous_cleaning=false`。公共 TACO/RoLID 结果只是预标注与板端
候选，必须等目标车低机位数据、空路面负样本、真实 HBM 和定位/障碍门禁通过后才
能进入自动清扫验收。

训练命令（训练机执行）：

```bash
pip install "ultralytics>=8.3,<9"
yolo segment train model=yolo11n-seg.pt data=data/taco_yolo/dataset.yaml \
  imgsz=640 epochs=150 batch=32 cache=disk device=0
```

原始公开图片分辨率较高时使用 `cache=disk`；`cache=ram` 可能在训练首轮之前耗尽主机内存。仓库训练脚本默认使用磁盘缓存，并把随机种子、数据路径、设备和最终权重位置写入实验目录。

训练机上可以直接把训练结果接入地图链路：

```bash
pip install -e ".[train]"
python -m sanitation_vision.cli infer --image example.jpg \
  --model models/s100p/sanitation_litter_yolo11n.pt \
  --leaf-model models/s100p/sanitation_leaf_coverage_yolo11n_seg.pt \
  --leaf-trigger-bottom-fraction 0.60 \
  --obstacle-model models/s100p/sanitation_obstacle_yolo11n_seg.pt \
  --camera configs/camera_example.json --output output/infer
python tools/export_ultralytics.py \
  --model runs/segment/train/weights/best.pt --image-size 640
```

当前 S100P 检测候选位于 `models/s100p/`。其中 `.onnx` 不是普通 Ultralytics 的扁平 `(1,5,8400)` 输出，而是由固定 commit 的 D-Robotics 官方 monkey-patch 生成的 `[cls, DFL box] × 3` 六输出模型；浮点检测头和 ONNX 输出等价检查已通过。OpenExplore `nash-m` 编译、INT8 精度、实板 FPS/功耗和千问并发尚未执行，详见部署文档和 `manifest.json`。

生成 `.hbm` 后，`infer/sequence` 可改用 `--runtime-backend s100p-hbm`。该适配器直接调用板端 `hbm_runtime`，完成 letterbox、Y/UV 双平面 NV12，并按 shape 而非声明顺序唯一匹配六输出检测或十输出分割张量；未反量化的整数输出、shape 歧义或运行期漂移都会失败关闭。它使 HBM 结果可以进入同一地图和规划接口，但由于当前工作区没有 S100P 与 `.hbm`，这里只验证了模拟 runtime 契约，不能声称实板吞吐或精度已经通过。

公开 GOOSE 小集还训练并导出了 `sanitation_leaf_coverage_yolo11n_seg.onnx`（十输出）。早期实验发现官方 train/validation 中存在同名采集序列，因此当前权重重新排除了全部 8 个验证序列后训练；在 16+16 帧诊断集、置信度 0.03 下源类像素 P/R/IoU/F1 为 0.141/0.364/0.113/0.204。官方类别表将 `leaves` 归入 Vegetation，所以该权重只能作为近场分割接口和量化协议测试件，不能替代或初始化环卫落叶模型。

同一严格序列隔离数据上曾训练 LR-ASPP/MobileNetV3 二值语义模型以验证“稠密区域→polygon→地图”协议：384×640、3.22M 参数，单个 `(1,2,384,640)` logits 输出。250 张训练的 v3 在独立 GOOSE 序列留出上 P/R/IoU/F1=0.687/0.395/0.335/0.502，ONNX 约 295 万个冻结阈值像素零分歧；工作站与板端 HBM 适配接口均已接通。**但后续官方 ontology 审计确认 GOOSE 的 `leaves` 属于 Vegetation，代表植被叶片，并不等价于环卫待清扫落叶。** 因此 `sanitation_leaf_coverage_lraspp_expanded_holdout_384x640.onnx` 已从“初始化候选”降级为语义运行时/地图接口测试件，其指标不得表述为落叶垃圾精度；真正 leaf-litter 模型必须使用明确标注的落叶或目标车数据重新训练、冻结阈值和验收。

`configs/ontology/sanitation_leaf_v1.json` 现将 leaf 明确定义为“位于可通行清扫面的脱落叶片”，并明确排除树冠、灌木、草地和绿化带；任何外部数据在进入 leaf 搜索或覆盖分割训练前，都必须提交带许可证、官方类别证据、标注类型、具名时区审核和目标本体哈希的 `dataset-semantic-alignment/1` 文件，再由 `tools/audit_dataset_semantics.py --require-qualified` 失败关闭。GOOSE 的拒绝记录位于 `configs/ontology/goose_leaves_alignment.json`。

pLitterStreet 的官方 CC BY 4.0 四类 polygon 标注已完成真实数据结构审计与重切分：15,138 张图、88,007 个清理后实例和 302 个保守相机序列，被原子分为 226/46/30 个 train/val/test 组且组间零交叉。脚本入口为 `tools/prepare_plitterstreet_grouped_coco.py`，独立报告位于 `output/dataset_semantic_audit/plitterstreet_grouped_v4_split_audit.json`。它当前只可作为候选检测/预标注来源：HTTP Range 抽查发现草地、河岸、土坡及不可清扫的垃圾堆，完整图片哈希、可通行地面和清扫容量标签仍缺失，因此 `configs/ontology/plitterstreet_alignment.json` 保持 `pending`；Trash bin 只进入静态障碍，Pile 不按类别自动清扫。

在上述边界内，V2 保留原来每组一张、与标签无关的锚点，只在 train 组内按稀有类别和组哈希各补最多两帧；因此训练从 226 图/909 框扩展为 774 图/3,865 框，而 46 图 validation 与 30 图 test 的文件、哈希和标签逐项不变。独立审计确认 850 张图全部可解码、框有限且归一化、跨 split 图像 SHA-256 零重复。50 轮训练后，只用 validation 按“最大化最弱类别 mAP50”选择 `epoch46.pt`：四类 mAP50 为 0.428/0.884/0.493/0.726，总体 mAP50/mAP50-95=0.633/0.462。随后一次性打开的 test 总体为 0.421/0.259，四类 mAP50=0.248/0.500/0.457/0.477；在冻结部署阈值下 test 微平均 P/R/F1=0.277/0.448/0.342。整体优于 V1，但跨域小塑料仍弱且远未达到 95%，不能称为目标车可用精度。开发机 RTX 4070 Laptop 的 PyTorch 单图 200 次平均 29.2 ms（34.2 FPS）也不是 S100P 数据。

候选模型运行必须显式声明契约和时间戳；这会将 `candidate_*` 写入限时黄色层、把 `bin` 写入障碍层，而不会生成清扫路线：

```powershell
python -m sanitation_vision.cli infer `
  --image frame.jpg `
  --model output/training/plitterstreet_candidate_balanced_yolo11n_50/weights/epoch46.pt `
  --search-model-contract candidate-plitter-v1 `
  --candidate-thresholds output/evaluation/plitterstreet_candidate_balanced_yolo11n_50/candidate_thresholds_val.json `
  --timestamp-s 12.5 `
  --camera camera.json --ground-plane plane.json --require-ground-plane `
  --min-score 0.10 --output output/candidate_frame
```

当前 validation 冻结阈值为 Plastic/Pile/Face-mask/Bin=`0.10/0.63/0.21/0.63`，对应 Recall=0.508/0.857/0.643/0.667，四类均满足预设 0.50 门，因此默认 CLI 可直接加载，不需要软件烟测 override。连续帧先完成时间确认，之后另由表面分割/深度、目标尺寸材质和危险复核生成 `sanitation-candidate-litter-verification/1` JSON，再运行 `tools/promote_candidate_litter.py`。工具核对源地图和三份门证据 SHA-256、具名审核者及时区时间，生成新地图与 promotion receipt，拒绝覆盖源图；失败任一门、旧/错地图或非有限坐标都会停止。端到端合成故障/成功对照位于 `output/candidate_litter_gate_demo_v2/report.json`，真实图最新烟测位于 `output/candidate_runtime_smoke_v3_balanced/`：3 个候选、0 个可清扫目标、0 m 路线。

另外从 V4 的每个 validation/test 采集组各按文件名哈希取一帧，构成 46+30 张、组间零交叉且 76 个 SHA-256 全唯一的公开跨域诊断集。五个现有 nano 权重都只在 validation 冻结阈值后打开 test；validation 最佳 F1 仅 0.386，test 观察到的最高 F1 仅 0.269，均远低于 0.95。640 输入下 test 目标最大边中位数只有 17.0 px，47.5% 小于 16 px。完整对比位于 `output/evaluation/plitterstreet_grouped_eval_v1/comparison_v1.json`；该 test 已被打开，只能作为诊断，禁止继续据此调参或选模。

当前最接近的公开 mask 候选是 CC BY 4.0 的 `kwonyongjae/fallen-leaves` v1（59 张实例分割图，41/12/6），但 Roboflow 导出要求登录、发布页无类别文字定义，故只登记为 `pending`。手工下载 YOLO segmentation ZIP 并解压后，可先运行下列审计；它会检查三段划分、图/标签配对、类别 ID、归一化 polygon、图片解码和跨划分内容哈希，并为每段生成轮廓抽查图。`pending` 允许生成审计报告，但加上 `--require-qualified` 会退出 2；只有逐图审核完成并将 alignment 正式签为 `qualified` 后才允许训练。

2026 年 Zenodo `DETECT LEAVES` 虽公开 9.6 GB 数据、YOLO polygon 训练目录和 nano-seg 权重，但官方方法明确整合葡萄、棉花等植物形态学集合，标注对象是 leaf blade/vein，并采用 360° 旋转增强和品种/物种元数据；它没有路面、扫路车相机或可清扫表面语义，官方记录审核时也未显示数据许可证。该来源已在 `configs/ontology/detect_leaves_botanical_alignment.json` 登记为 `rejected`，报告位于 `output/dataset_semantic_audit/detect_leaves_botanical_report.json`；不得因名字包含 leaf 或已有轻量权重而用于环卫落叶训练、初始化或精度声明。

KITTI-Materials 也已完成真实数据实审，而不是只看类别名：从京都大学官方 Google Drive 取得 700,057,925 字节归档，SHA-256=`aa69788f...70d86`，ZIP 2,014 个成员 CRC 全通过；官方代码固定 commit `fba7af7`。1000 张 1216×320 原图与 1000 张逐像素 mask 全部配对、内容 SHA 无重复，两个 800/200 官方划分均按 20/4 个场景零交叉。可是 class 16 `leaf` 在 1000/1000 帧出现并占有效像素 34.17%；覆盖 24 个场景的 53 张全分辨率复核显示其标的是树冠、树篱、灌木和盆栽等附着植被，即使“画面最低 leaf 区域”也不是路面脱落叶片。因此该来源已在 `configs/ontology/kitti_materials_leaf_alignment.json` 登记为 `rejected`，不能用于环卫 leaf 训练或预训练；完整哈希、像素统计和三张复核板位于 `output/dataset_semantic_audit/kitti_materials_leaf_v2/`。

ROADWork 的官方实例标注可作为障碍模型补充，但不是可通行面真值或整车安全证据。`tools/audit_roadwork_annotations.py` 会从 66,903,277 字节官方标注 ZIP 复核 17 类、polygon/bbox、GPS、视频和序列交叉；`tools/select_roadwork_obstacle_subset.py` 先覆盖来源组，再允许训练侧按配置扩展，并可用 `--frozen-validation-selection` 逐项锁死已有 validation。`tools/extract_remote_zip_members.py` 对近 10 GiB ZIP 做带 CRC、重试、`.part` 原子写入和断点复核的 Range 定点抽取；扩充版最终以单 worker 全量重算 832 个请求成员的尺寸/CRC/SHA。`tools/deduplicate_roadwork_selection.py` 发现并删除 train 内 3 组同内容异名 JPEG，优先且不可变地保留 validation，生成 765 train/64 val 的 `/3` 选择清单；`tools/prepare_roadwork_obstacle_yolo.py` 再将清单、选择报告和完整抽取报告的哈希绑定到两类分割转换，并拒绝跨 split 图像或来源组重合。当前 `data/roadwork/yolo_candidate_765x64_v2` 的 train 写出 9,457/1,647 个静/动态 polygon，validation 仍为原来的 773/212 个；旧 256 张 train 的图像内容也全部被覆盖。

`tools/evaluate_roadwork_obstacle_candidate.py` 会同时核对模型、数据 YAML 和转换报告哈希，并强制公开数据报告保持 `target_vehicle_deployment_eligible=false`、`motion_authorized=false`。扩充训练仍只在冻结的 64 图/985 实例 validation 上逐 epoch 选模，按较弱类别 mask mAP50 选择新 `epoch21.pt`：总体 box/mask mAP50 为 0.347/0.302，静态为 0.405/0.364，动态为 0.289/0.240；动态 mask mAP50/recall 相对首版 0.1676/0.1887 提升至 0.2400/0.2877。`tools/analyze_roadwork_obstacle_failures.py` 在固定 0.20 阈值和 box IoU 0.50 下得到 406 个正确匹配、7 个错类、572 个漏检和 452 个未匹配预测；512 个 `<16×16` 真值的正确类别召回从 19.5% 提升至 31.1%，57 个微小动态障碍从全漏改善为命中 7 个，但误报同步上升。新 D-Robotics 十输出浮点 ONNX SHA-256 为 `2f99b265...07947`，双级等价最大误差 `2.77e-5`，40 张 PTQ 图全部来自 train；清单位于 `output/deployment/roadwork_obstacle_765_epoch21_v2/manifest.json`。机器可读本体与待审 alignment 仍为 `pending`；道路或 Bike Lane 不能授权运动，单帧人员/车辆也不能冒充已测速度，工作站速度不能外推到 S100P。

`tools/select_roadwork_obstacle_operating_point.py` 会在一次低阈值推理后，按类别、固定 box IoU 扫描验证集阈值并同时报告最佳 F1 与召回约束配置。新候选的最佳 F1 阈值为静态/动态 `0.23/0.32`，微平均 P/R/F1=`0.559/0.391/0.460`；若要求两类 Recall≥0.50，阈值必须降到 `0.08/0.06`，微平均 P/R/F1=`0.224/0.502/0.310`，未匹配预测达到 1,713。该结果证明只降阈值无法兼顾召回与误报。`tools/run_s100p_onnx.py --class-threshold NAME=VALUE` 可复现类别独立过滤，但该 ROADWork 阈值文件不是目标车四类冻结阈值，不能传给 `target_vehicle` 模式或授权地图运动。

为检验上述源域成绩是否能迁移到真正的路面小障碍，现已取得 SegmentMeIfYouCan 的官方 RoadObstacle21/ObstacleTrack v2.0.0：207,582,233 字节、官方 MD5=`895fb36d18765482cc291f69e63d6da6`、ZIP CRC 全通过。公开 validation 为 30 张 1920×1080 图、45 个障碍连通区；另有 412 张无公开真值 test，只作未标注数据，不能训练或选阈值。使用 ROADWork 已冻结的 `0.23/0.32` 阈值单向评估，像素 P/R/F1/IoU 仅 `0.039/0.331/0.070/0.036`，45 个真值仅触碰 6 个、IoU≥0.25 仅 1 个，同时 35 个预测连通区有 28 个与真值零重叠。现有 GOOSE 障碍权重按既有 `0.20/0.20` 阈值稍好，但也只有 P/R/F1/IoU=`0.110/0.428/0.174/0.096`，45 个真值触碰 10 个、IoU≥0.50 为 4 个，149 个预测中 138 个零重叠。两套模型均出现大块路纹误报和小障碍漏检，故跨域结果明确否决“已有障碍模型足以安全避障”；报告与覆层位于 `output/evaluation/*_on_road_obstacle21_v1/`。

LostAndFound 小路障数据也已进入独立的非商业研究线：当前镜像的 `gtCoarse.zip` 为 37,756,896 字节，SHA-256=`53b6d3ab...e9ac`，与 TensorFlow Datasets 校验值完全一致，11,211 个 ZIP 成员 CRC 全通过。实包包含 1,036 train + 1,203 test=2,239 张标注，与当前 TFDS split 一致但比论文/README 的 2,104 张多 135 张；以归档实测为准并保留该差异。左目整包已按 173 个 Range 块断点取得，最终精确为 5,802,953,400 字节、SHA-256=`307f66002023ab597d309963b94990f5b9a8e5735ee729c3292647a66e9f2b18`，2,239 个文件成员逐个 CRC 全通过。其许可要求署名、禁止再分发、禁止数据及衍生物商业使用，所以只允许比赛/研究诊断与研究权重，不得进入商业部署候选。

第一张按 ZIP 中央目录定点抽取的原图已通过成员 CRC 与 SHA，并和 trainId mask 完整配对。覆层显示道路 `free` 区中包含大量肉眼可见的散落叶片，而 hazard 真值是远处儿童/玩具等凸起目标；这证明它的障碍本体合理但**不提供 leaf/litter 穷尽标注**。因此 `tools/prepare_lost_and_found_yolo.py` 只生成独立 `road_hazard` 单类研究集，并禁止把“没有 leaf 标签”当 leaf 负样本混入共享四类模型。2,949 个 hazard 连通区的尺寸审计还显示：按 640 长边缩放时约 32.4% 最大边不足 8 px、69.7% 不足 16 px；所有 hazard 像素 y≥264，所以实验冻结裁剪 `(0,256,2048,1024)` 并缩放到 `1024×384`，像素量仅为 640² 的 96%，但横向尺度由 0.3125 提高到 0.5。全量转换为 834 train/202 validation/1,203 official test，分别含 1,028/261/1,660 个连通实例；完整转换与密封 test 前转换的 train/validation 图像和标签逐样本 SHA 完全一致。

nano/small 对照按预注册规则只在 202 张 validation 上完成：YOLO11s-seg `epoch39.pt`、阈值 `0.30` 相对 nano 的组件 F1 绝对提升 0.0224，达到升档条件。其 validation 像素 P/R/F1/IoU=`0.8767/0.9107/0.8934/0.8073`；一对一组件 IoU≥0.25 的 P/R/F1=`0.9715/0.9157/0.9428`，IoU≥0.50 为 `0.9268/0.8736/0.8994`。冻结模型 SHA-256=`2a947824...a078`。官方 D-Robotics 分头导出得到固定 `1×3×384×1024`、十输出 ONNX，SHA-256=`55f8f326...4f74e`；源模型→分头→ONNX 全部等价，最大绝对误差约 `1.81e-5`。40 张 PTQ 图只来自 train，研究清单位于 `output/deployment/lost_and_found_road_hazard_yolo11s_epoch39_research_v1/manifest.json`。OpenExplore INT8/HBM、量化后精度、S100P+千问 A–E、目标车精度与安全资格仍未完成。

模型、epoch、输入和阈值冻结后才一次性揭盲 1,203 张官方 test。像素 P/R/F1/IoU 降为 `0.5809/0.6124/0.5963/0.4248`；一对一组件 IoU≥0.25 的 P/R/F1=`0.7935/0.5575/0.6549`，IoU≥0.50 为 `0.7678/0.5394/0.6337`。相对 validation，IoU≥0.25 组件 F1/Recall 分别下降 `0.2879/0.3582`，明确否决“公开域模型已达到 95% 避障”。转换的 1,660 表示源裁剪分辨率 polygon；最近邻缩放后只有一张图从 1 个细连接区域断成 2 个，因此评估真值为 1,661 个栅格组件。完整哈希证据见 `output/evaluation/lost_and_found_road_hazard_yolo11s_rect_v1/final_evidence_v2.json`。该 test 已打开，禁止再据此选模或调阈值；改进必须使用新训练/validation 数据，并另留新的未见 test。

`tools/evaluate_lost_and_found_candidate.py` 不使用会被 99.9% 背景支配的 accuracy 选模，而在派生 validation 上同时扫描像素 P/R/F1/IoU，以及八连通目标一对一 IoU≥0.25/0.50 的 P/R/F1；阈值选择首先最大化 IoU≥0.25 的组件 F1。官方 test 入口必须提供 validation 冻结报告，且重新绑定模型 SHA、转换报告 SHA 和唯一阈值，禁止在 test 上再次扫描。所有报告固定 `commercial_training_or_deployment_eligible=false`、`target_vehicle_deployment_eligible=false`、`motion_authorized=false`。

逐 epoch 选模由 `tools/select_lost_and_found_checkpoint.py` 执行两阶段 validation-only 规则：先用 mask mAP50/Recall/mAP50-95 将全部 checkpoint 缩到最多 8 个，再对短名单做完整阈值曲线和一对一组件匹配，以 IoU≥0.25 的组件 F1 为主指标。这样不会把 50×18 次大掩膜连通域扫描的成本塞进训练循环；在该选模阶段官方 test 保持密封，完全不参与模型、epoch、输入形状或阈值决策。

开发回放可另加 `--road-hazard-model` 运行这一单类分割器；适配器强制模型只能输出 `road_hazard`，再以显式 `LabelMappingDetector` 映射为 `static_obstacle`，因此沿用单帧立即阻断、两帧确认、可见 miss 撤销和遮挡阴影规则。该选项在 `supervised_trial` 与 `target_vehicle` 证据域均直接失败，既因为 LostAndFound 许可只允许非商业研究，也因为单目公开数据没有雷达/深度和目标车验收。它是对现有 ROADWork/GOOSE 障碍候选的研究对照，不是额外堆一个永久上板模型；最终应根据目标车完整标注决定替换、蒸馏到共享骨干，或仅保留为离线教师。

```powershell
python tools/audit_leaf_yolo_dataset.py `
  --root data\fallen_leaves_roboflow_v1 `
  --target-ontology configs\ontology\sanitation_leaf_v1.json `
  --alignment configs\ontology\roboflow_kwonyongjae_fallen_leaves_alignment.json `
  --output output\dataset_audits\fallen_leaves_roboflow_v1
```

`sanitation_obstacle_yolo11n_seg.onnx` 把 GOOSE 语义类归并为 `static_obstacle` 和 `dynamic_obstacle`，同样采用按序列隔离的数据。在 32 帧公开诊断集、置信度 0.20 下，动态障碍像素 P/R/IoU/F1 为 0.691/0.796/0.587/0.740，合并占据区域为 0.705/0.633/0.500/0.667；但静态设施实例 mask mAP50 仅 0.0478，且可视化仍有明显天空/树丛误铺。运行时只应投影掩膜最低接地带、要求多帧确认，并把该模型视为局部地图辅助证据，绝不能替代雷达、超声、碰撞条或独立急停。

建议从检测版快速建立召回，再切换分割版精修落叶堆、塑料膜等不规则目标。最终指标必须在实车冻结测试集上报告：`P >= 0.95`、`R >= 0.95`、`F1 >= 0.95`，并另报小目标、逆光、湿地、落叶堆和动态遮挡子集。

当前联合垃圾模型与 GOOSE 静/动态障碍模型可以通过 `--obstacle-model` 融合，便于先跑通闭环；量产方案应使用同一骨干的联合类别模型或共享特征多头模型，避免多模型吞吐与显存开销。垃圾与障碍训练集若只标各自类别，必须避免把“未标注的另一任务目标”错误当作负样本。

仓库已提供共享 nano 学生模型的数据构建入口：`tools/prepare_shared_student_yolo.py` 把公开域合成 `litter/leaf/static_obstacle/dynamic_obstacle` 四类分割集，按来源平衡 train，保留唯一 val/test 和分域 YAML，并可用 `--vehicle` 加入人工签核的目标车四类数据。该公开域实验用于比较一个模型与三模型级联的资源/精度取舍；由于各公开源并未在每张图上完整标齐四类，不能直接作为量产权重结论。

## 文档入口

- [比赛指标与验收口径](docs/COMPETITION_REQUIREMENTS.md)
- [算法与开源库选型](docs/ALGORITHM_SELECTION.md)
- [数据集与 95% 指标路线](docs/DATASET_PROTOCOL.md)
- [目标车视频抽帧、COCO 预标注与冻结验收闭环](docs/TARGET_VEHICLE_DATA_LOOP.md)
- [RDK S100P 量化与并发部署](docs/RDK_S100P_DEPLOYMENT.md)
- [清扫路径规划、能耗模型与 MCU 接口](docs/PLANNING_AND_MCU.md)
- [MCU C/C++ 定长帧解码骨架](firmware/README.md)
- [真实公共数据实验、阈值、测速与未满足门槛](docs/EXPERIMENT_RESULTS.md)
- [当前完成度与下一阶段入口](docs/PROJECT_STATUS.md)
- [系统配置示例](configs/system.yaml)

## 当前边界

- 当前工作站可执行 GPU 训练与 PyTorch 基准，但没有 S100P/OpenExplorer/HBRT 环境；工作站速度不能冒充板端性能，公共数据集指标也不能冒充实车 95% 验收结果。
- Ultralytics 官方当前说明代码、模型架构/权重及训练产物默认走 AGPL-3.0；闭源、嵌入式、机器人或商业部署需要适用的商业许可。LostAndFound 又单独禁止数据及衍生物商业使用，故其权重始终是隔离的非商业研究候选。逐资产边界与失败关闭规则见 [许可证与部署边界](docs/LICENSE_AND_DEPLOYMENT_BOUNDARIES.md)。
- 单目地面投影要求摄像头内参和完整车体外参已标定；坡道/颠簸场景还要求每帧可靠局部道路平面。非地面悬空目标只取接地点用于 2D 导航栅格。
- 仅凭 RGB 不足以对无纹理、透明、强反光障碍提供安全冗余。量产/比赛安全链应至少加入超声、2D/3D 激光雷达或深度相机，并由独立急停链兜底。
