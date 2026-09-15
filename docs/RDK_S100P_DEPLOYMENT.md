# RDK S100P 量化、部署与并发预算

## 硬件基线

RDK S100P 使用 6 核 Cortex-A78AE、Nash-m BPU 128 TOPS、24 GB LPDDR5；RDK S100 为 Nash-e 80 TOPS/12 GB。官方 S 系列 Model Zoo 支持 Ultralytics YOLO Detect/Seg；当前固定参考 commit 为 `aeed911b157866e0e8a8efa6f134a8c93e731af0`，其 S100P 环境要求为 RDK OS ≥4.0.4-beta、OpenExplore ≥3.5.0、Ubuntu 22.04/Python 3.10。

官方 Model Zoo 对通用 80 类 YOLO11n Detect 640×640 给出的 S100P 纯 BPU task latency 为 1.16 ms（单线程）。这说明 nano 检测器的算力风险较低，但不是本模型、整条摄像头链路或与千问并发的实测；DDR、CPU 后处理、NV12 转换、BPU 调度和温度降频仍可能成为瓶颈，所以所有交付结论以板端 profile 为准。

## 推荐资源隔离

- 摄像头 ISP/VPS 输出 NV12，直接送 BPU，避免 CPU BGR/RGB 往返复制。
- 视觉：固定 640×640 INT8，15-20 FPS；队列长度 1，丢旧帧不积压。
- 千问：异步低优先级；感知/急停消息不经过 LLM。
- 预处理、后处理、跟踪、地图线程分别绑定 CPU；C++ runtime 作为最终交付，Python 只做验证。
- 给视觉设硬预算：常驻内存 <1 GB、P99 <100 ms、持续运行 2 h 无降频/泄漏。

推荐把精度与算力冲突做成状态调度，而不是永久并行两个垃圾模型：

- `SEARCH`：常驻 `YOLO11n detect 640`，10-15 FPS，用于远距小目标、垃圾热力层和目标排队；
- `APPROACH/CLEAN`：仅当高置信目标进入近场 ROI 时，以 3-5 FPS 触发 `YOLO11n-seg 640` 精修落叶堆/塑料膜轮廓；
- 真实 pLitterStreet 序列独立诊断显示，640 输入下 test 目标最大边中位数仅 17.0 px、47.5% 小于 16 px。现有 TACO-det 升至 960 只把 validation F1 从 0.373 提到 0.433，仍不合格；因此 960 只能作为低频 SEARCH 的板端 A–E 消融项，不能默认常开。像素量增加 2.25 倍，工作站 PyTorch 延迟受 GPU 频率/缓存噪声影响，不能代替 640/960 两张最终 HBM 在与千问并发下的实测。
- pLitter 四类候选 SEARCH V2：YOLO11n，2.58M 参数、6.4 GFLOPs；validation/test 完全冻结，只在 train 组增加稀有类正样本，并按最弱类选择 epoch46，PT SHA-256 `68cc0510...918bac`。固定 D-Robotics 拆分头 ONNX 为 10,394,794 bytes、SHA-256 `8e210c72...cdde1`，六输出类别通道为 4，完整 shape 为 `(80×80×4/64,40×40×4/64,20×20×4/64)`；源头→拆分头→ONNX 等价全部通过，并从 V2 train 固定 40 张 PTQ 图。它只输出 `candidate_plastic/candidate_pile/candidate_face_mask/bin`，运行入口必须指定 `--search-model-contract candidate-plitter-v1`；前三类不能绕过 promotion gate 变成清扫目标。完整绑定见 `output/deployment/plitterstreet_candidate_balanced_yolo11n_50/manifest_v2.json`；四类 validation 冻结阈值 Recall 均通过 0.50 软件门，但冻结阈值 test 微平均 P/R/F1 只有 0.277/0.448/0.342，且 `authorized_for_autonomous_cleaning=false`，因为目标车/HBM/S100P 证据仍缺失。
- 960 分辨率候选 V1 只在相同的 46 图 validation 选择，未打开已经降级的 public test。最弱类 mAP50/mAP50-95 为 0.542/0.315；PyTorch validation 冻结阈值为 Plastic/Pile/Face-mask/Bin=`0.21/0.52/0.58/0.28`，微平均 P/R/F1=`0.707/0.543/0.614`。固定 `1×3×960×960` 的六输出浮点 ONNX 为 10,394,793 字节、SHA-256 `107cc94c...54a71`，输出为 `(120×120×4/64,60×60×4/64,30×30×4/64)`，随机张量两级等价通过。真实 validation 使用官方 127 填充时却不能直接继承 PT 阈值：公共解码结果为 P/R/F1=`0.509/0.563/0.535`；重新冻结 ONNX 阈值 `0.28/0.81/0.54/0.34` 后为 `0.611/0.530/0.567`，四类召回门通过。这一漂移已写入 profile 清单并要求最终 HBM 再次冻结阈值。目前只准进入 640/960 的板端 A–E profile，不得常驻、不得宣传 S100P 实时；所选 PT SHA-256 为 `f415d69a...e3eb87`，profile manifest SHA-256 为 `6d31e03f...970ef7`。
- 同运行时对照现已补全：640 的 ONNX 专用阈值 `0.19/0.60/0.15/0.51` 得到 P/R/F1=`0.482/0.543/0.511`，960 得到 `0.611/0.530/0.567`。960 以 2 个 TP/0.013 Recall 的代价减少 37 个 FP，F1 提升 0.0565；同机 ORT CPU 推理均值由 16.95 ms 增至 32.90 ms（1.94×）。因此板端顺序固定为：先编译 640 profile manifest V3（SHA-256 `6ebfea39...dbef2`），再在资源允许时编译 960；两者分别使用最终 HBM validation 重新选阈值，然后以同一千问进程跑 A–E。工作站时间和浮点 ONNX 指标都不构成 S100P 或目标车资格。完整对照 SHA-256 为 `be0654c0...8f88d`。
- `LLM_BUSY`：视觉队列仍为长度 1 且优先级高于千问；若 BPU/DDR P99 超预算，先降近场分割频率而不是积压旧帧；
- 量产优化：用同一 nano backbone 的垃圾+障碍联合类别模型替代永久双模型，近场 mask head 按状态启用。是否能共享执行图取决于 Nash 编译器与最终网络设计，不能先验宣称节省比例。

仓库现已实现 `NearFieldCascadeDetector`：SEARCH 没有候选或候选框底部未进入近场阈值时，完全跳过 segmenter；触发后用重叠的精细 mask 替换粗框，防止同一目标在单帧被地图累计两次。CLI 通过 `--leaf-model`、`--leaf-min-score` 和 `--leaf-trigger-bottom-fraction` 启用；图像高度 0.60 只是未标定时的回退门限，上车后必须依据相机模型改为约 3 m 的地面距离门限。

`sanitation_vision.runtime_scheduler.LatestFrameScheduler` 实现了上述在线策略的确定性核心。相机回调只保留一个未处理帧；新帧到达会原子替换旧帧，禁止形成 FIFO 延迟尾巴。工作线程按 `obstacle → SEARCH → near` 排序调度；连续 3 个整周期超过 100 ms 后进入 `degraded`（SEARCH 10 FPS、near 2.5 FPS），连续 6 个超时进入 `critical`（SEARCH 5 FPS、near 关闭），障碍模型始终保持 15 FPS。连续 10 个合格周期只恢复一级，避免负载在阈值附近振荡。

输入帧龄超过 150 ms 直接丢弃；任何模型在采集后 200 ms 才完成的结果不得发布，每个模型接受结果的采集时间戳还必须严格前进，防止并行任务乱序完成后用旧结果覆盖新地图。运动授权要求最新相机和最新**已接受的障碍结果**都不超过 250 ms，并要求相机时刻位姿及生产模式的局部道路平面对齐均不超过 150 ms。刚启动尚无障碍结果/位姿/道路平面对齐、相机断流、障碍模型异常或结果过期时均输出安全原因并撤销运动授权。该授权必须接入主机的 preempt STOP 状态机；独立雷达/碰撞条仍拥有更高硬件优先级。`tools/create_runtime_overload_demo.py` 是调度逻辑烟测，不是 S100P 时延证据。

独立 `cleaner-vision` 多模型服务另增加车速感知的算力重排：车速超过开发阈值
0.60 m/s 或速度证据超过 150 ms 时，只关闭 refine/leaf/surface，保留 obstacle+search；
障碍请求率为 `max(模式 FPS, |v|/0.10m)`。过期速度按最大支持速度 5 m/s 请求
50 FPS并把空间采样标为失败，不继续相信旧低速值。该空间指标只计算已调度相机帧间距，
最终运动资格仍由本节主运行时的**成功发布障碍结果龄**和独立安全链决定。板测入口可用
`cleaner_vision.board_benchmark --vehicle-speed-mps <恒定场景速度>` 分别测停车、清扫、
巡航和故意超出相机节拍的失败场景；CLI 常量不是真实里程计证据。

录制数据的多模型回放另支持 `cleaner_vision.multimodel_service --speed-trace <jsonl>`。
轨迹逐帧记录有符号速度和相对相机采集时刻的样本年龄，回放器把年龄重绑定到当前单调
时钟；缺帧、跳号、非有限值、未知字段和超范围值均拒绝。该实现只补齐阶段 A 的速度同步
回放入口，输出固定 `live_odometry_validated=false`；板端实时 ROS 2/车辆总线接收器尚未实现。

## 相机—位姿同步

障碍和垃圾投影必须使用**相机曝光/采集时刻**的车体位姿，禁止直接读取推理完成时的“最新 odom”。`PoseBuffer` 接收严格递增的里程计/SLAM 样本，在相邻样本间对位置做线性插值、对 yaw 做跨 ±180° 的最短弧插值；默认最大插值间隔 200 ms，只允许最多 50 ms 的恒速外推。相邻样本若暗示线速度 >3 m/s 或角速度 >180°/s，按定位跳变拒绝，不将该帧写入地图。

板端在完成帧—位姿对齐后调用 `record_pose_alignment(camera_timestamp_s)`；调度器要求最近成功对齐的相机时间不超过 150 ms，且不得声称对齐到晚于最新相机帧的未来时间。无位姿、位姿间隔过大、外推超限或定位跳变都使 `motion_authorized=false`，进入同一个 preempt STOP/ACK 门禁。目标车 1.2 m/s 时，200 ms 的错用位姿可直接造成约 0.24 m 平移误差，已超过建议的 0.20 m 障碍落点 P95 门槛。

## 局部道路平面同步

`GroundPlaneBuffer` 接收车体系的单位法向、平面偏移、置信度与明确来源，按相机采集时间对法向做球面插值、对偏移线性插值，并只允许 ≤50 ms 的短时外推。默认拒绝超过 200 ms 的样本包围间隔、>90°/s 法向突变、>20° 坡度、>0.30 m 偏移或 <0.80 置信度。`PerceptionPipeline` 对一帧的 mask/接地带一次性做向量化射线—平面求交，不为每个点重复求逆；同步失败时该帧不写图。板端成功后调用 `record_ground_plane_alignment(camera_timestamp_s)`，并在 `RuntimeSchedulerConfig(require_ground_plane_alignment=True)` 下把缺失或 >150 ms 的平面证据接入 STOP 门禁。

道路平面需要描述“路面相对车身”的几何，可来自雷达/深度点云、悬架/轮胎接地点模型，或 IMU 与上述来源/高程地图的融合。原始 IMU 只给车身相对重力姿态，无法单独区分整车沿坡面倾斜与局部路面相对车体倾斜，因此 `raw_imu` 类来源被拒绝。`tools/create_ground_plane_demo.py` 仅以 8° 合成坡面验证接口与失效门禁；其数值不能充当实车平面估计精度。

仓库的 `estimate_ground_plane()` 可直接处理车体系 `N×3` 近地点云：默认 128 次 RANSAC 去除障碍离群点，再以 3×3 协方差特征分解做两轮精修。它不占 BPU，1220 点合成云在当前工作站 CPU 约 6.55 ms/帧；S100P 上应分别测 P50/P95/P99，并根据雷达频率降低平面估计率、由 `GroundPlaneBuffer` 对齐到相机帧，不能照抄工作站耗时。只发布同时满足点数、内点率、残差、二维覆盖、坡度、偏移和置信度的结果；路缘占比过高、点云过窄或传感器被泥水遮挡时必须停止发布并触发时效门禁。

## 动态障碍跟踪与预测占据

图像级 ByteTrack 可提供 ID，但运动估计必须在已做相机时刻位姿补偿后的地图坐标中完成，否则本车行驶会被误认为障碍物速度。`DynamicObstacleTracker` 使用外部 ID 或类别一致的预测位置最近邻，默认两帧确认、1 s 超时、最大 5 m/s，并用一阶平滑速度产生 2 s 恒速预测。每个预测点的半径随时间增长，置信度随时间衰减；预测圆只写占据，不做 ray-clearing。预测层每帧整体替换并与真实动态观测层取更保守概率，不能跨帧累加饱和。该算法仅用于提前撤销/绕开风险路线，不能替代雷达 TTC、独立急停或更完整的行人行为预测。

静态视觉端点单帧即阻断，但在 `static_confirmation_window_s=1.0` 内需要不同采集时间戳的第二次命中才转为持久证据。同帧多模型重复框不得叠加 hit 或端点占据。超过窗口后还必须累计 `static_clear_visible_misses=3` 次有效负观测：每次都要求当前相机帧已接受、位姿/道路平面同步合格、该 map cell 位于重新计算的地面视场 mask 内，并且当前帧检测先处理；重新检出会清零 miss。相机断流、同步失败、重复处理同一时间戳、转向后离开视场都不得增加 miss。视场 mask 是视觉负证据门禁，不是碰撞安全真值，独立雷达/超声仍可持续占据或抢占停车。

CPU 跟踪和预测必须纳入板端日志。生产 A–E 分析增加 `--require-dynamic-prediction-evidence --max-dynamic-tracking-p99-ms 10`，每帧记录 `dynamic_tracking_ms`、活动轨迹数和预测占据 cell 数。若实板 P99 超预算，先降低非安全 near 分割与垃圾 SEARCH，不得通过关闭动态障碍分支获得表面 FPS。

相机模型支持完整 `rotation_camera_to_vehicle` 和 `translation_camera_to_vehicle_m`，不再假定相机位于车体中心或只有俯仰角。上车前先对去畸变画面用 `tools/calibrate_camera_ground.py` 求解；该工具使用 RANSAC 平面 PnP 和内点精修，明示坏点击，只在至少 8 个空间覆盖合格内点、内点率 ≥75% 和至少 4 个物理分离验证点全部通过后才写可部署 JSON。内参、分辨率、裁剪/缩放或去畸变方式变化后旧外参不可继续使用。

板端规划、在线路线监视和离线路线验收必须加载同一份 `sanitation-spatial-safety-envelope/1`。它将独立地图落点 P95、定位 P95、底盘横向跟踪 P95 与车体/工程余量相加形成静态净空，并只对动态层额外加入“移动障碍速度×障碍龄/反应/制动时间 + 本车 P95 停车距离”。计划 JSON 内嵌生成包络；当前包络变大、计划缺失包络或包络未由 `evidence_scope=target_vehicle` 测量报告合格生成时，生产入口必须拒绝运动。短期软件调试可显式使用 `--allow-unqualified-safety-envelope`，该开关不得进入车载启动脚本。

速度同样属于上车资格而非普通调参。先用 `tools/calibrate_motion_profile.py` 分析至少 10 次底盘速度阶跃，取指令延迟 P95 和达到的减速度 P05；再按每档至少 6 次、100 件、3 种垃圾材质、2 种路面及完整组合验证回收率。总体和每个材质/路面/组合均须 ≥95%，分层摆放量分别至少 20/20/10 件，最高合格速度才能成为 `cleaning_speed_mps`。生产 `plan/sequence` 必须通过 `--motion-profile-limits` 加载合格的 `sanitation-motion-profile-calibration/2`；入口重放原始 JSONL，核对输入/报告哈希和所有分层结果，计划再将报告身份与资格内嵌到 `speed_profile`。在线监视与离线验收均拒绝无资格计划。`--allow-unqualified-motion-profile` 只供桌面烟测。

## 模型转换路径

1. 训练机必须使用官方 `export_monkey_patch.py` 导出 BPU 友好的固定形状 ONNX；普通 Ultralytics 扁平输出只能作为浮点基准，不能直接替代六输出部署模型。
2. 准备独立于 test 的代表性校准池，覆盖暗光、逆光、雨后、空路面和密集落叶。官方 `mapper.py` 建议每次抽 20-50 张；本仓库已用 TACO/RoLID train 各 20 张生成首轮 40 张校准集，实车到位后必须替换/补充。
3. 在 x86 Ubuntu 22.04 的 OpenExplore ≥3.5.0 环境中，以 S100P 的 `--march nash-m` 运行官方 `mapper.py` 生成 `.hbm`。
4. 校验浮点 ONNX、量化仿真和板端输出；各输出节点余弦相似度目标 ≥0.999，最低不低于 0.99。
5. 若 INT8 掉点明显，先检查 RGB/NV12、letterbox、scale、输出顺序和 NMS；确认无接口问题后再用混合量化或 QAT。
6. 用 `hrt_model_exec perf` 测纯模型，用完整 C++ pipeline 测端到端；二者必须区分报告。

官方统一 Model Zoo 的 Ultralytics 协议使用 NV12 runtime 输入。常规检测输出通常按三个尺度组织 `[cls, box] * 3`，分割为 `[cls, box, mask_coeff] * 3 + proto`；具体以所固定版本的 README 和 `hb_model_info` 为准。

## 当前可直接接续的产物与命令

- 浮点权重：`models/s100p/sanitation_litter_yolo11n.pt`，SHA-256 `b48f27e...600f08`；
- S100P 头布局 ONNX：`models/s100p/sanitation_litter_yolo11n.onnx`，opset 11，SHA-256 `f42592a7...c7e356`；
- PTQ 图片：`models/s100p/calibration_images/`，TACO/RoLID train 各 20 张，清单内含逐文件 SHA-256；
- 头布局验证：`output/evaluation/taco_rolid_balanced_clean_yolo11n_15/s100p_head_equivalence.json`，源模型→拆分头及拆分头→ONNX 均通过。
- 实验性落叶覆盖分割：`models/s100p/sanitation_leaf_coverage_yolo11n_seg.{pt,onnx}`，ONNX 为十输出协议；当前严格版已从训练中排除全部 validation 同名序列，`models/s100p/leaf_calibration_images_strict/` 含 40 张严格训练图。公共 32 帧诊断像素 F1 仅 0.204，禁止作为实车合格结论。
- `sanitation_leaf_coverage_lraspp_expanded_holdout_384x640.onnx` 是 3.22M 参数 LR-ASPP/MobileNetV3、单个 `(1,2,384,640)` logits 输出，ONNX 数值等价与工作站/HBM 适配协议均已通过。2026-09-08 复核官方 labeling policy 后确认其 GOOSE ID 5 训练标签确指道路/小径上的 fallen-leaf patches；模型可作为 ≥400 px 密集覆盖块预训练及 HBM 接口候选。但它不标小块/单片落叶，GOOSE-Ex 还有语义污染且 Alice F1 仅 0.243，所以禁止作为目标车精度、量产或运动授权依据。`leaf_calibration_images_expanded_v3/` 只可用于该受限候选的 PTQ 工程试验；最终 leaf HBM 仍须加入实车完整标注并重新执行 ONNX、OpenExplore、INT8 validation、密封 test 和 S100P A–E 并发矩阵。
- LostAndFound `road_hazard` 是许可隔离的非商业研究候选，不是量产第四模型。开发 `infer/sequence --road-hazard-model` 强制单类输出并映射为静态障碍；`supervised_trial`/`target_vehicle` 会失败关闭。冻结候选为 YOLO11s-seg `epoch39`、阈值 0.30，采用 `1024×384` 道路带，像素量为 640² 的 96%；固定十输出 ONNX SHA-256=`55f8f326...4f74e`，浮点等价最大误差约 `1.81e-5`，train-only 40 图 PTQ 池与哈希清单位于 `output/deployment/lost_and_found_road_hazard_yolo11s_epoch39_research_v1/`。官方 model-zoo commit `aeed911` 报告 S100P 640² YOLO11n/s-seg BPU task 为 1.45/2.31 ms、CPU 后处理 5.0 ms，但这些 COCO 数字不能外推到自定义矩形模型、更不能代表相机端到端或千问并发；仍必须实编 HBM 并跑 A–E，若 small 并发预算失败则按冻结策略回退 nano。
- 上述 LostAndFound small 在冻结的 1,203 图官方 test 上，IoU≥0.25 组件 P/R/F1 只有 `0.7935/0.5575/0.6549`，像素 IoU 只有 `0.4248`，相对 validation 组件 F1 下降 `0.2879`。因此即使 OpenExplore 编译与板端速度合格，也不能因算得快就获得目标车避障资格；必须用目标车低机位完整标注重新训练，并另设未见 test。公开 test 已揭盲，禁止继续据此在 nano/small、epoch、阈值或输入尺寸间选择。
- 可通行面开发基线：`models/s100p/sanitation_traversable_surface_lraspp_384x640.onnx` 同为 3.22M 参数 LR-ASPP，输出 `(1,2,384,640)` nontraversable/traversable logits，冻结阈值 0.75。250/32 张 GOOSE 严格序列隔离的原分辨率 IoU/nontraversable recall=0.8332/0.9607；12 图 ONNX 等价最大 logit 误差 `3.81e-5`、294.9 万像素 1 个阈值分歧。`OnnxTraversableSurfaceModel` 会核验模型与 verification SHA、输入输出 name/shape/type，先把 logits 双线性恢复至原图再 softmax/阈值化，并由 `sequence` 保存 0/255 mask 和 SHA。该适配器明确是 host development only，不能替代 S100P HBM 或目标车资格。
- 实验性障碍分割：`models/s100p/sanitation_obstacle_yolo11n_seg.{pt,onnx}`，两类十输出协议，`models/s100p/obstacle_calibration_images/` 含 40 张严格训练图。公开 GOOSE 动态障碍像素 Recall=0.796、IoU=0.587，但静态实例 mask mAP50 仅 0.0478；仅可作为局部地图辅助证据。
- ROADWork 源域障碍预训练候选：`output/deployment/roadwork_obstacle_765_epoch21_v2/roadwork_obstacle_765_epoch21_candidate.{pt,onnx}`，两类十输出协议；所选新 epoch21 在与首版逐项相同、来源组隔离的 64 图 validation 上总体/静态/动态 mask mAP50=0.302/0.364/0.240，动态类较首版 0.168 绝对提升 0.0724。ONNX 为 11,410,772 bytes、SHA-256 `2f99b265...07947`，双级浮点等价最大绝对误差 `2.77e-5`。同目录 `manifest.json` 哈希绑定转换、选模、最终评估、PT/ONNX 和等价报告，`ptq_calibration_train40/` 仅含 train 图且与 validation SHA 零重合。公开域 box-IoU 阈值扫描的最佳 F1 配置为静态/动态 `0.23/0.32`，但微平均 Recall 仅 0.391；强制两类 Recall≥0.50 会令微平均 Precision 降至 0.224。`run_s100p_onnx.py` 支持 `--class-threshold NAME=VALUE` 并已生成对应 smoke，但高置信建筑误报仍存在，因此只存放在候选输出区；不得覆盖默认模型、进入目标车清单或授权运动。OpenExplore INT8/HBM、量化后精度、S100P 延迟/功耗和千问并发均未执行。

在 OpenExplore 主机中从仓库根目录执行：

```bash
python3 third_party/rdk_model_zoo_s/samples/Vision/ultralytics_yolo/x86/mapper.py \
  --onnx models/s100p/sanitation_litter_yolo11n.onnx \
  --cal-images models/s100p/calibration_images \
  --output-dir models/s100p/compiled \
  --march nash-m --quantized int8 --optimize-level O2 \
  --cal-sample-num 40
```

当前 Windows 工作站没有 `hb_mapper`，因此仓库没有伪造 `.hbm`。编译后必须先用官方 Python/C++ YOLO11 Detect 示例，以 `classes-num=1`、`reg=16`、`strides=8,16,32`、`score-thres=0.11` 解码，再完成浮点/量化/板端逐阶段精度核验。若量化后在任一验证域 mAP50-95 绝对下降超过 0.02，先停止上车并排查预处理与量化敏感层。

若要在 OpenExplore 主机继续量化 ROADWork 候选，应使用它自己的 train-only 校准池和独立输出目录，避免与现有默认障碍模型混淆：

```bash
python3 third_party/rdk_model_zoo_s/samples/Vision/ultralytics_yolo/x86/mapper.py \
  --onnx output/deployment/roadwork_obstacle_765_epoch21_v2/roadwork_obstacle_765_epoch21_candidate.onnx \
  --cal-images output/deployment/roadwork_obstacle_765_epoch21_v2/ptq_calibration_train40 \
  --output-dir output/deployment/roadwork_obstacle_765_epoch21_v2/openexplore_int8 \
  --march nash-m --quantized int8 --optimize-level O2 \
  --cal-sample-num 40
```

该命令只产生待验证编译件；必须把浮点 ONNX、量化仿真和 HBM 在同一冻结 validation 上复评并回写新的哈希证据，才可讨论是否优于 GOOSE 候选。即便公开 ROADWork 精度不下降，也仍不能替代目标车低机位数据和雷达/深度急停冗余。

pLitter 候选 ONNX 编译时改为 `classes-num=4`，并严格保留上述类别顺序；PTQ 只用其绑定的 `calibration_images/` 训练图，不能混入 val/test。最终 HBM 必须重新在 validation 产生预测，不能继承 `.pt` 的阈值或 test 数字；随后才可执行 S100P A–E 矩阵（单视觉、加地图、加规划、加确切千问模型、热稳态全链路）。在 A–E 的 FPS/P99、DDR、BPU 核占用、内存、温度和功耗日志完成前，9.9 MB 浮点 ONNX、6.4 GFLOPs 与工作站 27.7 FPS 只能说明模型规模合理，不能证明“千问同时运行后仍满足实时”。

LR-ASPP GOOSE 落叶覆盖块候选不是 YOLO 十输出模型，必须单独编译并保留一个背景/落叶 logits 输出。它可验证 OpenExplore 算子、单 logits、HBM 后处理及覆盖块预训练，但不得据此宣称单片落叶或目标车量产资格；最终 leaf 模型必须混入并以实车完整落叶标注验证，使用与最终训练域一致的校准池：

```bash
python3 third_party/rdk_model_zoo_s/samples/Vision/ultralytics_yolo/x86/mapper.py \
  --onnx models/target/leaf_coverage_fallen_leaf.onnx \
  --cal-images models/target/leaf_calibration_images \
  --output-dir models/s100p/compiled_leaf_lraspp \
  --march nash-m --quantized int8 --optimize-level O2 \
  --cal-sample-num 40
```

若该 Model Zoo 包装脚本强制假定 YOLO 输出，应改用同版 OpenExplore 的通用模型编译入口，保持输入 `384×640`、NV12、`1/255` 缩放和单 logits 输出；不得修改网络后仍沿用当前 ONNX 哈希或阈值。仓库 `S100PHbmLeafCoverageDetector` 对原图直接双线性缩放（与训练一致，不 letterbox），接受一个 NCHW `(1,2,384,640)` 或 NHWC `(1,384,640,2)` 浮点 logits 输出，整数输出在缺少正式反量化契约时直接拒绝。

可通行面 ONNX 也必须走通用单-logits 编译入口，不能套用 YOLO 六/十输出 mapper 假设。仓库现已提供 `S100PHbmTraversableSurfaceModel`：按 shape 唯一识别乱序的 Y/UV 输入，支持 NCHW/NHWC 单 logits，拒绝整数/非有限输出与运行期 shape 漂移；`sequence --surface-model-backend s100p-hbm --surface-threshold <validation值>` 可在线生成二值 mask。目标车模式要求 HBM SHA、与阈值无关的完整 runtime contract 及其规范化 SHA、单独冻结的 validation 阈值全部绑定在表面证据中。`build_surface_annotations.py`、`predict_surface_validation.py`、`select_surface_threshold.py`、`predict_surface_test.py` 和 `evaluate_surface_test.py` 已把具名像素审核、model-only validation、双约束阈值冻结、无真值 test 推理和固定阈值一次揭盲串成失败关闭链。当前只用模拟 runtime 验证接口；仍须使用目标车 train-only PTQ 图片编译，并以真实目标车 val/test 完成该链。公共 ONNX 的 0.75 阈值、工作站约 14 ms 纯推理和约 109 ms 含 I/O/后处理均不得外推为 HBM 性能；RoLID 单帧跨域 IoU/nontraversable recall 已下降到 0.4067/0.8908，进一步说明不能直接上车。

三个垃圾/落叶/障碍 HBM 也必须完成 `predict_vehicle_validation.py` → `select_vehicle_thresholds.py` → `predict_frozen_vehicle_test.py` → `evaluate_vehicle_acceptance.py`。正式 `sequence --evidence-scope target_vehicle` 强制增加 `--perception-acceptance <sanitation-target-vehicle-acceptance/2>`；运行器不仅检查 `passed=true`，还要求 acceptance 档、全部严格检查键、默认样本量/距离段/困难工况门槛、空路误报门槛、数据集指纹、阈值文件 SHA 和三个 HBM 的 SHA/协议/runtime-contract 全部一致。烟测报告、放宽参数得到的报告或 validation-only 阈值均不能授权 MCU。

两套分割模型应分别用各自严格训练校准目录执行相同的 `nash-m` 编译，并以 10 个输出节点、32 维 mask coefficient/prototype 解码。落叶 `classes-num=1, score-thres=0.03`；障碍 `classes-num=2, score-thres=0.20`。量化回归除实例 mAP 外还必须重跑像素 IoU/Recall，并在目标车数据上检查每千帧误占据与近场漏障碍。

仓库 `decode_drobotics_yolo11()` 已实现与官方六输出协议一致的 sigmoid、DFL dist2bbox、逐类 NMS 和 letterbox 坐标还原，返回现有 `Detection` 对象，可直接进入投影、概率地图与规划器。HBM runtime 输出若为定点张量，必须先按每个输出节点的量化 scale/zero-point 反量化；不得把 int8 数组直接传给解码器。

十输出分割协议由 `decode_drobotics_yolo11_segment()` 解码：除相同的 DFL/NMS 外，还组合 32 维 mask coefficient 与 160×160 prototype，去除 letterbox 后提取原图坐标多边形。检测与分割两套解码均已有合成测试和真实浮点 ONNX 烟测；HBM 输出同样必须先反量化。

矩形道路带不得在导出时悄悄变回正方形。`tools/export_ultralytics.py --image-size HEIGHT WIDTH` 已支持固定矩形普通 ONNX，`tools/verify_s100p_heads.py --image-height HEIGHT --image-width WIDTH` 会按各自 H/W 计算 stride 8/16/32 三尺度与 H/4×W/4 prototype，逐输出对比源 PT、D-Robotics 拆分头和 ONNX。`S100PHbmDetector` 的 NV12 双平面、输出 shape 重排和 decoder 本来就按独立宽高工作。LostAndFound 候选使用 `384×1024` NCHW；若 ONNX/HBM 任一阶段回到 `1024×1024`，运行时契约 shape 将不匹配并失败，而不是接受三倍填充开销。

这里的 `384×1024` 仍指原先冻结的 small 道路带实验，不应外推成目标相机最佳形状。后续用 nano `epoch47`、同一 0.20 阈值对 RoadObstacle21 做固定输入诊断：`384×1024/640×640/640×1024` 的 IoU≥0.25 连通区召回为 13/18/21（分母 45）。因此独立 `road_hazard_research` manifest 把 640×640 登记为首个 HBM 测量点，把 640×1024 登记为条件第二点；二者都禁用、不替换主障碍模型。必须分别编译和测量，运行时不得自动 resize 到另一个合同，也不得把工作站 CPU 时间当作 BPU 时间。该线受 LostAndFound 非商业条款约束，只有未来用可商用的目标车标注重训并通过密封 test 才可能进入产品候选。

仓库现提供 `S100PHbmDetector` 板端适配器：它按官方 S100/S100P Python API 使用 `hbm_runtime.HB_HBMRuntime`，验证模型恰有一个 graph、Y 输入为 `1×H×W×1`、UV 输入为 `1×H/2×W/2×2`，以灰度127 letterbox 后转换为连续 NV12 双平面。官方 C++ 示例不会盲信输出声明顺序，而是按 shape 匹配；适配器现在同样以 stride 8/16/32 空间尺寸和类别/64维DFL/32维mask/prototype 通道唯一重排6个检测输出或10个分割输出，缺失、重复歧义或加载后 shape 变化都会失败。运行时契约记录 graph、输入/输出名、shape、dtype 和实际解码顺序，并以 SHA-256 绑定 validation、test 和目标车回放。

锁定的官方 mapper/runtime 表明默认 INT8 模型在出口包含反量化节点，Python 示例直接把 `HB_HBMRuntime.run()` 的返回值作为 logits；因此本项目不额外猜测或套用自定义 scale，避免二次反量化。若实际 runtime 仍返回整数张量，说明编译出口契约不同，适配器会直接失败；必须先在 OpenExplore 中把正确的反量化出口编入 HBM 或按该编译版本的正式 API 修改并重新冻结 validation，绝不把 int8 当浮点 logits。无板单测已覆盖输入布局、乱序输出、shape 歧义/漂移和整数输出拒绝；真实结果仍必须在 S100P 上获得。

编译出最终 HBM 后，板端单图接口为：

```bash
python3 -m sanitation_vision.cli infer \
  --runtime-backend s100p-hbm \
  --leaf-model-protocol semantic-logits \
  --image data/target_route/frames/000001.jpg \
  --model models/target/litter_search.hbm \
  --leaf-model models/target/leaf_coverage.hbm \
  --obstacle-model models/target/obstacle_semantic.hbm \
  --min-score 0.11 --leaf-min-score 0.45 --obstacle-min-score 0.20 \
  --camera output/target_camera/camera_calibrated.json \
  --ground-plane output/target_route/ground_plane_000001.json \
  --require-ground-plane --output output/target_route/frame_000001
```

正式精度证据必须直接来自最终 HBM，而不是先验收 `.pt` 再假设量化无损。板端先运行：

```bash
python3 tools/predict_vehicle_validation.py \
  --capture-manifest data/target_capture_001/dataset_manifest.json \
  --group-splits data/target_capture_001_reviewed/group_splits.json \
  --runtime-backend s100p-hbm \
  --leaf-model-protocol semantic-logits \
  --litter-model models/target/litter_search.hbm \
  --leaf-model models/target/leaf_coverage.hbm \
  --obstacle-model models/target/obstacle_semantic.hbm \
  --litter-floor 0.01 --leaf-floor 0.01 --obstacle-floor 0.01 \
  --output output/target_vehicle_v1/validation_predictions_hbm.json
```

当 leaf 使用 `semantic-logits` 时，validation 推理会为每张图额外保存压缩的 `uint16/65535` 稠密概率及 SHA-256；阈值选择器在这些像素上重算边界、P/R/IoU/F1，而不是按区域平均分筛固定 polygon。随后用同哈希、同后端、同模型协议和同运行时张量契约的 HBM 运行 `predict_frozen_vehicle_test.py --runtime-backend s100p-hbm --leaf-model-protocol semantic-logits`。工具会在打开 test 前检查四类 validation 召回约束和契约哈希；最终验收再次核对阈值文件哈希、模型哈希、协议、后端以及 graph 输入输出契约。这样 `.pt`、中间 ONNX、旧 HBM、重新编译后的 HBM或输出布局发生变化的 runtime 都不能继承另一份模型的阈值/精度结论。

连续图像、同步位姿/道路平面、规划和 MCU 的完整命令见 `docs/TARGET_VEHICLE_DATA_LOOP.md`。Python HBM 入口用于功能闭环和取证；最终吞吐/低抖动部署仍应把同样的 NV12、六/十输出解码和 `Detection` 契约移到官方 C++ API，并用 A–E 矩阵实测。A–E 前必须运行 `build_s100p_deployment_manifest.py`，把四个最终 HBM、四类与表面 test 证据、实际千问文件、量化/上下文、板号和运行时版本锁成 `sanitation-s100p-deployment-manifest/1`；所有事件携带同一清单 SHA。严格分析输出升级为 `/7` 并绑定原始 JSONL，正式 `sequence` 必须传 `--board-acceptance`，旧兼容报告或换模型后的旧日志不授权运动。

## 板端验收矩阵

| 模式 | 千问 | 视觉 | 必测项 |
|---|---|---|---|
| A | 关闭 | 单路 640 | 最大 FPS、P50/P95/P99、CPU/BPU/DDR、温度 |
| B | 空闲驻留 | 单路 640 | 内存占用与首次响应 |
| C | 连续生成 | 单路 640 | 视觉 P99、掉帧率、千问 token/s |
| D | 连续生成 | 检测+地图+录像 | 2 h 稳态、温度、内存泄漏、降频 |
| E | 故障注入 | 正常视觉 | 相机断流、模型异常、队列拥塞后的安全状态 |

采集建议：每帧记录 capture、preprocess、BPU enqueue/dequeue、postprocess、tracking、mapping、publish 的单调时钟；同时记录模型版本、阈值、输入 hash、温度和频率。每条 `vision` 事件还必须写 `frame_age_ms`、`obstacle_age_ms`、`pose_age_ms`、`ground_plane_age_ms`、`dynamic_tracking_ms`、`dynamic_track_count`、`dynamic_prediction_cells`、`queue_depth`、`scheduler_mode`、`motion_authorized` 和 `published`。生产验收启用道路平面和动态预测两个 evidence 开关；严格门槛为队列深度 ≤1、已发布帧 P99 龄 ≤200 ms、允许运动时的障碍证据 P99 龄 ≤250 ms、位姿与道路平面对齐 P99 龄均 ≤150 ms、跟踪 P99 ≤10 ms，并拒绝在旧证据下继续运动。

`tools/analyze_board_acceptance.py` 的严格档默认拒绝不完整矩阵：A 必须含范围合法的 CPU/BPU/DDR 利用率，B 必须含千问空闲驻留内存和首次响应，C/D 必须含正 TPS/合法 TTFT，D 必须达到 2 h、启用地图与录像、证明无降频并满足内存增长门槛，E 必须对相机断流、模型异常、队列拥塞逐项记录安全状态响应。所有模式还必须提供完整帧龄/障碍龄/位姿龄/平面龄/动态预测/队列/调度/发布/运动授权字段；C/D 的视觉 P99 会与 A 基线比较。每个事件必须绑定同一部署清单 SHA；`--profile smoke` 只用于检查日志接线，不能作为板端验收结论。

## ROS 2/TROS 接口建议

- 输入：`/camera/image_raw` 或零拷贝共享内存 NV12、`/odom`、`/tf`，以及带时间戳的车体系局部道路平面。
- 输出：`/perception/litter`（类别、score、mask、track_id、map pose）、`/perception/dynamic_obstacles`、`/local_semantic_grid`。
- 地图：`sequence --global-map-output` 已支持按 SLAM `map` 位姿滚动提交 tiled atlas，并从最新全局 revision 提取局部图；转换为 `nav_msgs/OccupancyGrid` 后动态层进入 local costmap，确认垃圾层进入 coverage planner 的目标队列。连续任务用上一 checkpoint 作为 `--global-map-input`，必须保持参数与单调时间一致且输出新目录。当前 Python atlas 尚未完成 S100P 2 h 内存/磁盘/P99 测试。
- 垃圾目标队列：必须传递相机采集单调时间戳；默认 1 s 内两次命中才确认，并以 0.30 m cell-to-footprint 半径关联不同帧的投影抖动。同一时间戳的重复检测不得增加 hit。未确认 cell 超时删除，确认目标保留到 MCU 清扫完成 ACK，禁止按“离开视野”直接删除；板端配置必须保持地图 `litter_confirmation_hits` 不高于规划器 `minimum_litter_observations`。1 s/0.30 m 都必须在目标车 validation 上冻结，不能用 test 调参。
- 跨区任务调度：`GlobalServiceScheduler` 只从确认垃圾层建立跨 tile 区域目录，候选层不参与。生产输入必须是绑定 atlas lineage/revision、当前同步起点和原报告 SHA-256 的合格 Nav2 路径代价；开发态欧氏下界禁止上车。输出永远不直接授权运动，Nav2 进入窗口后仍需从最新地图运行局部安全规划。板端 A–E 日志应另记录区域数、全局代价耗时、选中 region ID、地图 revision 和失效重算次数。
- `AtlasGridNavigationPlanner` 可在接入 Nav2 前做低频软件回归：少量区域自动 A*、多区域单次 Dijkstra，默认未知阻断、静动态分层膨胀、禁止斜穿角并设 cell/总扩展硬上限；其 provenance 固定不合格，不能进入 `target_vehicle`。20,000 m² 合成图的一次 131,826-cell 自动 A* 在当前工作站约 549 ms，相同代价的 Dijkstra 约 757 ms；搜索与窗口 NumPy payload 约 13.05 MB。尚未测 Python heap、S100P CPU、与千问争用或热稳态；量产仍建议用 Nav2/C++ 和分层路线图。
- 全局 Nav2 路径必须离线/旁路通过 `evaluate_global_navigation.py`：以独立且时间同步的测绘/雷达 atlas 流式采样复算净空、未知覆盖和里程，形成哈希 acceptance。目标车默认预算为 100 条路径、每条/合计 10,000/50,000 waypoint、每条/合计 100,000/250,000 采样点和 2,500,000 个真值窗口 cell，调度入口拒绝缺失或放宽这些预算、区域 ID/质心不匹配，以及只有 Nav2 自身声明而无合格收据的输入；同时要求 acceptance 净空不低于当前目标车合格空间安全包络。调度只把被选中的原始 waypoint 及 atlas manifest/导航/acceptance/包络 SHA 写入 `sanitation-global-route-handoff/1`，该文件仍不授权运动；路线执行期间由实时雷达/超声和 STOP/ACK 抢占。该验收适合任务切换时低频运行，不应放进高频相机线程。
- MCU 桥：下行发布固定 40 字节命令，上行保存固定 24 字节完成 ACK；二者 magic 不同。桥接节点必须把 ACK 原始字节交给主机顺序状态机，不能把“串口发送成功”翻译成“动作完成”。只有绑定 checkpoint 的清扫 drive 返回 completed/cleaning ACK 后，主机才运行 `clean-commit` 生成新 revision 地图与哈希收据；ACK 重放、跳号、异计划、动作/清扫位不符或 CRC 错误均失败关闭。
- 计划切换：计划身份绑定地图 lineage/revision、目标、路线、清扫半径、安全包络和命令。清扫提交或新障碍使地图 revision 改变后，丢弃尚未执行的旧计划帧，从最新同步位姿重新规划；安全失效时先等待带 `preempt=1` 的 STOP 完成 ACK。量产路径不得调用 development-only 的人工 target 或字符串 STOP-ACK 捷径。
- 安全：视觉节点 heartbeat 超时或时间戳过旧时，规划器进入降速/停车；LLM 状态不影响安全状态机。

## 上板前仍需的实物信息

- 精确板卡型号、RDK OS/OpenExplorer/libdnn 版本；
- 千问模型参数量、量化位宽、上下文长度、BPU 核/内存占用；
- 摄像头分辨率、帧率、内参、畸变、安装高度/俯仰/偏航；
- 是否有 IMU、轮速计、GNSS、2D/3D 雷达或深度相机；
- 清扫工作距离、最小垃圾尺寸、期望车速和制动距离。
