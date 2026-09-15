# S100P cleaner-vision 实施计划与当前证据

日期：2026-09-08

## 2026-09-10 叶片语义 HBM 接口实验

叶片覆盖 LR-ASPP 已成功生成 S100P HBM 并在板上加载。原 ONNX 的首个 MobileNetV3 SE
分支含近零权重，OpenExplorer 在偏置 requantization 阶段溢出；仅将该已证明数值死亡的
分支折叠为逐通道 `HardSigmoid(fc2_bias)` 常量，12 张冻结公开样本上 logits/概率最大误差
均为 0、阈值像素分歧为 0。最终 HBM 为 6,715,728 字节，接口是 NV12 640×384，输出
float32 `1×2×384×640`。

但该模型的 **INT8 精度门禁失败**：0.65 冻结阈值下 17 张 sequence-holdout 的 recall/F1
仅 0.0051/0.0101；严格只用 15 张 validation 选择 0.34 后，holdout recall/F1 仍仅
0.0119/0.0228。因此它只保留作工具链接口证据，禁止接入预标注、地图、路径或生产。
下一版应改用更适合 PTQ 的轻量分割结构或 QAT，再按同一 public → target-vehicle 冻结门禁
重验。证据见 `evidence/leaf_hbm_interface_candidate_20260910.json`。

## 2026-09-09 平面场景范围收敛

按用户确认，运行环境先限定为公路、人行道和广场等局部可近似为单平面的铺装区域。
地图主产品收敛为障碍物占据层、车辆外形膨胀后的碰撞代价层、动态障碍过期层和垃圾候选层；
不再把复杂地表语义、草地/碎石/坡面精细分类或视觉自由空间雕刻作为当前验收门。机器可读合同见
`config/flat_ground_obstacle_profile_v1.json`。

该收敛不等于放宽碰撞安全：障碍分割只投影 polygon 的最低接地包络，至少两帧确认；
未知、过期或未标定区域按占据/停车处理。真实运动仍要求目标车相机标定、独立碰撞传感器、
制动距离和并发尾延迟全部通过。垃圾框只作为目标，不得反推自由空间。

## 任务边界

视觉进程与已验收的 `cleaner-ai` 分离。视觉事实消息绝不发送到
`/run/cleaner-mcu/command.sock`；没有可靠定位时不生成假 `map` 坐标；任何后续
`clean_point` 联调显式 `execute=false`。当前没有真实 MCU ACK，不会把 JSONL 审计
误称为底盘执行。

## 四部分实施计划

### 1. 相机

1. 先用只读探针盘点 `/dev/video*`、`/dev/media*`、`/dev/v4l-subdev*`、USB 与
   media graph。探针现还会逐节点读取 V4L2 capability/format 和 media topology，并
   记录 I²C 设备/驱动、相机相关内核模块、设备树、HBN/VIO Python/库/包、D-Robotics
   release 候选文件、内核与根分区余量；它不启动视频流也不改 media graph。
2. 阶段 A 使用离线图片/视频，保留真实 capture monotonic 时间接口。
3. 确认实际型号和 MIPI/USB 接法后，实现有界帧队列、丢旧帧、断流重连；原始帧
   不经过 `cleaner-ai`。
4. 固定曝光/分辨率/畸变校正配置，并测断流恢复与 8 小时稳定性。

官方资料显示 S100 camsys 默认是 hbn 模式，部分模块才支持 V4L2；USB UVC 节点也
可能从 `/dev/video8` 开始。因此首次板端盘点扫描全部 video/media/subdev 节点和
sysfs 身份，不为获得 `/dev/video0` 而切换 MIPI 内核模块。官方 USB 相机样例仅用于
确认安装内容，实际抓帧要等接口身份和模式确定后进行。

当前证据：交接时没有视频/media 节点；2026-09-08 本次 Windows 盘点中 RNDIS 网卡
未枚举，SSH 和 ping 均超时，故板端实时状态尚未复核。COM6 可被只读打开但未发送
任何字节。

后续已按操作者授权通过 COM6 恢复 RNDIS，并以专用 Ed25519 密钥严格校验主机身份后
重新盘点：板端仍没有 `/dev/video*` 或 `/dev/media*`，AR0820/MAX96712/MAX9295 仅见于
参考设备树/驱动占位，不能据此认定 EXEED 相机芯片或链路。`hobot-camera`、`hobot-dnn`、
`hobot-multimedia` 4.0.5 和 ROS 2 Humble 已存在；实际相机、扩展板供电和 SerDes 身份仍
需物理核验，故没有改 DTBO、没有重启板卡、没有启用摄像头服务。

操作者随后提供了四只 EXEED 周视相机信息，目标组合按左前、正前、右前、车尾四路预设。
2026-09-10 操作者已把四路冻结为 `J2100_A/704001945AA=正前`、
`J2100_B/702000865AA=左前`、`J2100_C/702000865AA=右前`、
`J2100_D/704001942AA=车尾`。B/C 为两只同料号物理实例，必须用端口/channel ID 和耐久左右标签区分。
角色映射已完成，但 Sensor/profile/实流/标定继续
保持未决。已新增严格的
`cleaner.camera-rig-preset/1.0` 加载器和
`config/exeed_four_camera_rig_ROLE_BOUND_NOT_STREAM_VALIDATED_20260910.json`：原生分辨率、FPS、像素格式、
Sensor、SerDes、采集节点、同步、内参与外参均为空，故 `runtime_ready=false`。同轴接头
也不被当作 GMSL2/FPD-Link 证明。

去畸变核心现支持 Brown-Conrady 和 OpenCV fisheye 两种校准模型，原生尺寸不匹配时失败
关闭，并强制校准/独立验证数量、画面覆盖度和 RMS/P95/max 重投影误差门；remap 表在
启动时预计算。每路先在原生尺寸校正，再保持长宽比 letterbox 到 640 或 960，感知路径
不拼接全景；跨相机融合只发生在该路内参、外参、时间戳和地面定位全部合格之后。当前
没有真实标定图，所以没有伪造系数，也尚未接入常驻采集。完整边界和上板核验顺序见
`docs/CAMERA_RIG_EXEED_PRESET.md`。

独立视觉包现也包含板内 RANSAC 平面 PnP 外参标定器。它只接受去畸变原生像素与
`base_link` 实测地面坐标，强制拟合集和独立验证集物理分离，审计图像/地面覆盖、内点率、
相机高度和像素/米制误差。只有 `evidence_scope=target_vehicle` 且全部门通过才会创建
哈希绑定的相机输出；合成数据即使数学拟合通过也不发布可部署文件。当前无目标相机实流和
控制点，功能已就绪但三路外参仍未完成。操作流程见 `docs/TARGET_CAMERA_CALIBRATION.md`。

为缩短实际链路打通后的数据闭环，现已实现独立
`cleaner-vision-capture-v4l2`：它把“可采集”和“可定位运行”分成两道门。前者仍要求三路
物理方位、链路、实流、原生模式和唯一 `/dev` 节点全部核验，但不要求尚待采集的内外参；
后者继续要求完整内外参与独立验证。采集器使用每路长度有限的队列和采集完成单调时间做
三路配对，过时/溢出帧计数并丢弃，断流有界重连，输出不可覆盖的 JPEG、精确 rig 快照、
逐图/JSONL SHA-256。所有采集报告固定禁止定位、地图写入和运动。当前模板因方位、链路和
节点未决仍会失败关闭，所以这只是阶段 C 的安全准备，不是目标相机已经接通的证据。
实现、三处回归、板端候选/服务状态和失败关闭结果汇总于
`evidence/three_camera_capture_layer_20260909.json`。

采集输出到既有数据治理链的适配也已实现：`cleaner-vision-finalize-capture` 会再次校验 rig、
原始 bundle JSONL、每张 JPEG、逐路序号/时间和三路 skew，再生成与现有工具逐字段兼容的
`sanitation-target-capture/1` 与 `sanitation-target-capture-fingerprint/2`。切分原子单位定义为
“整次三路同步录制”，`physical_camera_role` 只区分左前/正前/右前，不参与拆组。两份合成
录制经现有 `tools.merge_vehicle_captures` 实际合并为 12 帧、2 个独立 group，指纹完全一致；
这只证明数据合同闭环，不代表目标相机或真实数据精度。机器可读证据见
`evidence/target_capture_manifest_bridge_20260909.json`。

### 2. YOLO 模型

1. 阶段 A 固定类别表、序列级 train/val/test、阈值和指标脚本。
2. 当前已有单类 `litter` YOLO11n，适合证明接口与板端资源起点，但不满足细分类与
   95% 目标；其验证最差域 F1 约 0.493，不能作为最终模型。
3. 优先训练 8 类可清扫垃圾，同时把动态/静态障碍作为独立逻辑输出。导出固定形状、
   拆分头 ONNX，然后用与 S100P 4.0.5 匹配的 OpenExplore/HBDK 转换 HBM。
4. 板端先用 `hrt_model_exec` 图片回灌，核对 PC/ONNX/HBM 数值、框和 NMS，再进入
   独立常驻进程；不覆盖 `/opt/cleaner-ai/python`。
5. 记录 YOLO 单独及和 ASR/Qwen 并发时的 P50/P95/P99、FPS、RSS、ION、BPU、温度。

当前证据：本机存在 `sanitation_litter_yolo11n.pt` 和固定 640×640 ONNX；尚无 HBM
视觉模型或板端 HBM 基准。`vendor/` 是 LLM SDK，不等价于视觉模型编译工具链。
官方 4.0.5 下载页也将 OE 算法工具链与 LLM 工具链分开提供；具体 OE/HBDK 版本仍以
板端运行时和镜像 release 信息为准，不凭文件名猜测兼容性。

2026-09-08 已在板内用真实公开图完成一份 ARM64 OpenCV-DNN float32 兼容性基线：
640 模型在 2/4 线程下均值分别为 202.07/112.22 ms，即约 4.95/8.91 FPS；该结果明确
不是 BPU/HBM 证据，也未达到 15 FPS 起点，因此不会作为量产运行时。测试后
`cleaner-ai` 保持 active、`NRestarts=0`、17/17 单测通过，SenseVoice/Qwen 健康。
机器可读汇总见 `evidence/board_cpu_onnx_baseline_summary_2026-09-08.json`。

与 RDK OS 4.0.5 对应的官方 OpenExplorer 3.7.0 已校验下载并解压到独立 x86_64
`CleanerVisionOE` WSL；HBDK4 compiler 4.7.5、HMCT 2.6.5 正在按官方依赖建立隔离环境。
编译器不安装到 ARM64 板内；板内只接收最终 HBM 并做回灌。首个编译对象已固定为有
类别表和双域测试审计的 `sanitation_litter_yolo11n.onnx`，量化图片只从其 TACO/ROLID
训练清单确定性抽取，禁止使用 test。尚未产出 HBM，因此阶段 B 仍为进行中而非通过。

独立进程现已提供 `s100p-hbm` 图片回灌入口：复用主工程中按 shape 匹配 Y/UV
两输入和六/十输出的失败关闭解码器，并把预处理、HBM runtime 调用、后处理分开
计时。该入口只有在真实 `.hbm`、板端 runtime 和回灌结果齐全后才可标记阶段 B
通过；当前只是已测试的运行代码，不是板端成功证据。

四角色 HBM 计划另有 `cleaner-vision-multimodel` 独立回放进程：严格校验四个 HBM
文件、SHA、任务类型和二分类类别数，按实时节拍调用同帧调度/融合并写 JSONL。由于
目前没有目标相机标定和同步位姿，该进程不创建 map bridge、不发布 MCU 指令，所有
定位与板端并发资格仍为 false。

阶段 A 已形成四角色候选集合：障碍、通用垃圾搜索、候选语义细分、可通行表面。
四个浮点 ONNX 共约 43 MiB，文件哈希已复核，但不是最终 HBM。调度器使用长度为 1
的最新帧槽，每帧最多三个模型任务；障碍始终最高优先级，候选细分/表面模型只有在
存在候选且同一采集帧也运行 SEARCH 时触发，典型组合是“障碍+搜索+交替一个辅助
角色”。连续超时先停可选模型、再降低 SEARCH 频率，障碍配置频率不降低。
所有初始 FPS 都标记为板端并发测量前的假设，必须由真实 P99/BPU/DDR/温度结果替换。

调度器现可接收与相机采集时钟同步的车速。超过开发阈值 0.60 m/s 或车速样本超过
150 ms 时，只停 `refine/leaf/surface`，保留 `obstacle+search`；障碍请求频率提高到
`max(模式 FPS, |v|/0.10 m)`。两次已调度障碍帧之间的估算行程超过 0.10 m 会记录
空间采样违规；旧速度不按低值乐观外推，而按最大支持 5 m/s 请求 50 FPS并直接标记
采样不可证明。`board_benchmark --vehicle-speed-mps` 已能测量不同恒速负载。主机确定性
smoke 对 0.2/1.2/2.0 m/s 分别验证“保留精修”“关闭辅助但保留安全角色”和
“20 FPS 请求下 60 ms 帧距产生 0.12 m 违规”，见
`evidence/speed_aware_scheduler_host_smoke_v2_2026-09-08.json`。这些阈值、时钟和行程均为
开发合同；未接真实里程计、未测推理结果发布龄、停车距离、HBM 与功耗，不能授权高速运动。

多模型独立回放进程现已实现 `--speed-trace`：严格读取从 frame 0 连续覆盖每一帧的
`cleaner.vision-speed-trace-sample/1.0` JSONL，以 `sample_age_ms` 在当前回放单调时钟中
重建速度采样时刻并传入调度器。指定轨迹时不允许缺帧后静默沿用旧速度；示例和协议见
`config/replay_speed_trace_example_NOT_VEHICLE_VALIDATED.jsonl` 与 `docs/speed-evidence.md`。
该功能完成的是阶段 A 的录制数据时间对齐，不代表阶段 C 的实时里程计或阶段 D 的 ROS 2
消息接口已经实现。

2026-09-08 最新连接复查中，Windows 没有枚举 USB/RNDIS 网卡、没有
`192.168.137.0/24` 路由或板端 ARP，只有 Clash 虚拟隧道启用；所以 0 ms ICMP 应答和
端口表面连通不能证明板端可达。SSH 在认证前的 key exchange 阶段 reset，8088 HTTP
发送失败。因此没有执行板端摄像头/工具链复盘、HBM、§15.1–15.4 或文件迁移，也没有
串口写入。机器可读记录见 `evidence/board_network_identity_2026-09-08.json`。

2026-09-08 复核 GOOSE 官方 labeling policy 后，新增第五个**可选**落叶覆盖头：ID 5
确指道路/小径上的 fallen-leaf patches，但存在 400 px² 标注下限和跨平台污染。其
12.88 MB LR-ASPP ONNX 已做数值等价并固定 0.65 阈值，登记在
`config/optional_leaf_coverage_candidate_v1.json`。四角色路径保持兼容；五角色计划会
让落叶头以低频运行，但只允许和同帧表面头组成原子任务组，并在过载时一起先降级。该头尚未转 HBM、
尚未做 Qwen+SenseVoice 并发测量，也不能授权地图清扫目标或运动。

落叶帧现强制与可通行面头组成同帧 `OBSTACLE+LEAF+SURFACE` 三任务事务，SEARCH
延后到相邻周期，保持每帧上限不变。2026-09-08 的语义复核发现“在落叶 polygon 内
寻找道路概率”本身不成立，因为密集落叶遮住了道路；运行时现改为 polygon 外侧的
即时上下文环确定性采样 257 点，半径为短边 10% 且限制在 6–48 px。表面均值或有效
比例未过 0.80 时，polygon 仍发布作诊断，但不会进入候选垃圾地图；图像外的环样本计为
无效，缺少 polygon 时门禁直接失败。早期 spot frame0005 和 47 图“polygon 内采样”
报告均保留为历史证据，不能描述当前运行语义。

同一冻结 leaf 模型对 47 张 GOOSE-Ex 真实图的批量复放显示：原始候选覆盖 20/23 个
正样本帧。旧通用 surface 改用上下文环后，门后为正 5/23、负 6/24；严格 hardscape
实验头在仅供诊断的 0.65 门下为正 1/23、负 0/24，但人工查看唯一通过项仍在草地。
真值上下文审计进一步发现 23 个正帧只有 7 个在 leaf 外环具有至少 50% 硬质路面，
达到 80% 的为 0，因此该公开子集本身也不能评定城市硬质路面正例召回。严格头的公共
隔离留出 F1=0.9545 只说明源域像素分割，不能覆盖这一外部失败；它没有替换当前候选，
更不能写入实车候选垃圾地图。机器可读证据见
`evidence/surface_gate_semantic_correction_2026-09-08.json`、
`evidence/real_leaf_batch_47_context_ring_v2/` 和
`evidence/real_leaf_batch_47_hardscape_ring_v3/`。

为减少 S100P 模型数，还试验了一个共享 MobileNetV3-Large 骨干、独立 leaf/hardscape
LR-ASPP 头的网络。参数从两个独立模型合计 6,436,616 降至 3,464,664（约 46.17%），
但等权和 leaf-loss×2 两次试验的 leaf 内部留出 F1 分别只有 0.3875/0.4009，低于独立
leaf 基线 0.5017。两套权重均拒绝且未导出；参数缩减不是 S100P 时延、BPU 或能耗实测。

为补足硬质道路跨域证据，又从 MCubeS 官方 9,956,714,691 字节远程 ZIP 按 Range
请求抽取官方 train/val/test 各 8 个不同场景中位帧，共 24 对 RGB+材料 ID 真值，未下载
整包。冻结 0.65 阈值的 strict-hardscape ONNX 全图 F1/IoU/non-hardscape recall 为
0.7039/0.5431/0.9162；图像下部 55% 诊断 ROI 的 F1/IoU 为 0.8225/0.6985。模型对
asphalt/cobblestone 响应 97.45%/98.17%，对 grass/leaf 响应 9.34%/0.44%，但对
gravel 仍有 58.52% 危险误分。24 帧覆层还显示材料标签会把混凝土/砖建筑立面与路面
共用 ID；该数据不含可通行性、障碍高度或扫盘能力真值，官方 leaf 例图也是树冠而非
地面落叶。因此本结果只增加公共跨数据集诊断，不改变候选拒绝状态，不可写入实车地图。
机器可读证据为 `evidence/mcubes_hardscape_cross_dataset_24.json`。

障碍分支又以同一 LostAndFound nano checkpoint、0.20 冻结阈值和公共分割解码器完成
固定形状跨域消融。RoadObstacle21 的 45 个真值连通区中，原 `384×1024`、
`640×640`、`640×1024` 在 IoU≥0.25 下分别召回 13、18、21 个；后两者像素 F1
为 0.556/0.616。`640×640` 相对原形状只多 4.17% 像素，登记为第一上板测量点；
`640×1024` 多 66.67% 像素，只在 HBM 与现有 Qwen/SenseVoice 并发预算通过时测第二点。
tiny 连通区召回仍至多 3/13，整体召回仍不足一半。该分支受 LostAndFound 非商业条款
约束，且公开 validation 已打开，只能用于研究诊断，不能训练/选阈值、替换量产障碍头、
写入实车碰撞安全层或授权运动。可机读配置与证据见
`config/experimental_road_hazard_candidate_v1.json` 和
`evidence/road_obstacle21_input_shape_ablation_2026-09-08.json`。

为检查瓦片推理能否以更小模型补远距 tiny，另在读取结果前固定“全帧+左右半帧、
宽度 10% 重叠”的三次 640×640 规则。它把 IoU≥0.25 召回从 18/45 提到 21/45，
但 F1 只有 0.568、IoU≥0.50 只有 16/45；单次 640×1024 同为 21/45，却达到
F1=0.616、20/45，理论量只有 15.5 而非 28.8 GFLOPs。因此三视图策略明确拒绝进入
常驻和条件板测清单；仅可在新的密封连续序列和实板功耗支持后考虑停车低频复核。
机器可读否决证据见 `evidence/road_obstacle21_tiled_inference_ablation_2026-09-08.json`。

目标车数据闭环的审核队列也已针对远距微小目标加固：bbox 先按检测器实际 letterbox
换算到模型输入，短边 ≤6/≤12 px 标记 tiny/small；同一采集组内“前后帧同类存在、
中间帧缺失”且相邻间隔 ≤2 s 时，标记为单帧掉检候选。新增风险分只作为主 priority
相同后的排序项，不把启发式当真值；test 在推理前被跳过并由函数二次拒绝。公共 11 帧
回放识别 8 帧 tiny、2 帧 small、3 帧时间掉检候选，证据为
`evidence/active_review_queue_real_sequence_2026-09-08.json`。仍需板端恢复后采集目标车数据、
人工修订并签核，公共回放不能提升目标车资格。

目标车数据进入预标注前又增加了元数据覆盖预检。它只接受当前 `/2` 采集指纹并复算，
检查外部分组对全部 capture group 的精确覆盖、组内来源一致性，以及 test 的 1000 帧、
10 个视频组、3 个班次、3 条路线和四类困难工况各 50 帧/3 组。两帧事务合并 fixture
如实失败，并输出 998 帧、8 组、1 班次、1 路线和四工况全部缺失的最小补采量；它不读取
图像、模型或真值，也不评估空帧、类别实例、距离分桶等标注门槛。机器可读证据为
`evidence/target_capture_metadata_preflight_2026-09-08.json`，目标车与运动资格均保持 false。

为避免人工逐图随机划分把连续视频泄漏到 test，主工程又增加了元数据独立的确定性
分组建议器。它只在 `/2` 清单仍为 `unassigned` 时工作，以完整原视频组为原子，先满足
test 的 1000 帧/10 组/3 班次/3 路线和困难工况覆盖，再保留至少 3 个 validation 与
3 个 train 组；同图重复、同一原视频跨组、组内来源漂移或已有 split 均失败关闭。
覆盖不足时 CLI 返回非零并且不创建分组文件；覆盖充足也只产生待人工复核建议，不冻结
test、不授予模型/车辆资格。证据见
`evidence/target_capture_split_planner_2026-09-08.json`。

2026-09-10 已补上 proposal 到正式冻结 lineage 之间的缺口。新增
`cleaner_vision.target_split_freeze` 只接受当前 `/2` 指纹、完整且声明待人工复核的
metadata-only proposal，并由具名复核人执行冻结；它独立复算 1000 test 帧、10 个 test
采集组、3 个场次、3 条路线以及逆光/湿地/落叶堆/阴影的覆盖门，而不信任 proposal 中的
缓存布尔值。每个 source-video capture group 只能属于一个 split，所有 frame/video split
同步写入，新指纹纳入 split 身份；源数据已有 split、来源 SHA 漂移、组不全、覆盖不足、
缺复核人或携带资格/运动冒领均失败关闭且不覆盖输出。板内 6 项专项测试通过；该工具只
证明数据隔离，不提升目标车模型、地图或运动资格。

2026-09-10 又补齐了此前缺少的盲测人工标注边界：train/val 预标注与 test 空标注包现在
由同一冻结分组生成，但 test 包在加载任何模型前建立且永远不含模型 annotation；所有分区
图像在推理前检查路径、存在性和 SHA-256。独立审核后的 development/test COCO 只能按冻结
图像集合合并，test 中的 `score`、`source_model` 和未审核建议状态会失败关闭。合并结果仍为
`ground_truth=false`，必须针对精确 COCO 重新逐帧签核并通过既有 finalizer。纯标准库入口和
合并器已同步到板端非生产候选 `vision_022`；主机相关回归 44 项、板端候选全量 195 项通过，
生产仍为 `vision_020`，`cleaner-ai` active 且 `NRestarts=0`。证据见
`evidence/blind_test_annotation_loop_2026-09-10.json`。这只证明数据泄漏门禁，尚无目标相机
真值，不能提升模型、地图或运动资格。

同日继续补齐板内 HBM 预标注：`tools.preannotate_vehicle_hbm` 使用哈希锁定的模型清单，先
完整校验三个分区图片，再只对 train/val 运行垃圾、静/动态障碍分割和 COCO 动态障碍三个
现有 HBM；独立验收器复核输出哈希、精确图集、每图模型角色和 test 零推理。两张公共开发图
的真实板端烟测完成 6 个 HBM 任务并产生 38 条待审核建议，独立验证通过；单模型平均总耗时
约为 41.0/23.6/21.2 ms。当前没有 leaf 专用 HBM，人工必须主动补单叶/叶堆 polygon，且这些
公开模型均不提升目标车资格。烟测还发现板端 `NTPSynchronized=no`、墙钟落后约一年、RTC
为 1970；修复前 UTC 字段不作可信日期证据，采集/融合继续只依赖单调时间。证据见
`evidence/hbm_preannotation_smoke_20260910.json`。

落叶专项公开数据已完成四源审计：GOOSE 可作为受限密集覆盖块预训练来源；Roboflow 59 图数据需要账号下载，且三张公开预览
实际是室内白纸上的带枝叶植物；`ilyalyovwork/leaves` 只有 13 张已叠加预测的道路场景
绘图，没有原图、真值 mask 或权重；`Fallen_leaf218` 的 Git 树也没有 README 所称的
408 图数据、标签或权重。后三者都未被计入可复现训练集，精细单片落叶资格仍为 false，
细节见 `docs/fallen-leaf-data-audit.md`。

### 3. 坐标定位

1. 初始协议始终发布 2D 框，位置默认 `valid=false`。
2. 有 RGB-D/双目时采用掩码/框内稳健深度；单目只对地面目标采用标定后的射线-地面
   交点，并保存内参、畸变、`camera_optical_frame→base_link` 外参和误差。
3. 通过同一采集时钟关联 `base_link→odom/map` TF；TF 过期、深度无效、目标离地、
   时间不匹配时继续输出无效位置。
4. 用实测点位报告平均、P95、最大位置误差。只有满足门限的稳定/可达目标才能进入
   `garbage-target`，并由任务层去重和选择。

已实现的离线地图桥只接受通过上述定位链得到的 `map` 坐标。由于当前检测消息没有
同步相机原点或可见地面 mask，障碍融合只写端点占据，不生成自由射线；这保证不会
因缺失几何信息错误清除已有障碍。真实相机/TF 验证完成前，默认 localizer 继续输出
`valid=false`，地图保持不变。

地面交点 localizer 的代码已实现：加载时绑定标定文件 SHA-256，并强制独立验证点
数量、mean/P95/max 误差门；运行时检查分辨率、车体遮挡像素、有效前向地面交点及
PoseBuffer 的单调时间插值/外推限制。仓库只提供故意不合格的字段模板，不提供虚假
实车标定。目标相机未标定前该模块不能开启。

### 4. 进程间通信

1. 首版独立 Python 进程发布 `cleaner.vision-detections/1.0` 与
   `cleaner.vision-status/1.0` 小型 JSON 元数据到
   `/run/cleaner-vision/detections.sock`；不发送 JPEG。
2. 每帧使用单调时间、严格递增 `frame_seq` 和类别感知稳定 `track_id`。
3. ROS 2 导航栈确定后，用自定义 `.msg` 替换长期 JSON topic；快速桥接仍保留 schema
   版本检查。
4. APP 接口仍是未实现建议。只有独立服务稳定后，再决定 APP 直连或在
   `cleaner-ai` 增加小元数据桥。
5. 视觉目标到现有 API 的唯一早期联调路径是 `/v1/command` + `execute=false`，检查
   `clean_point / 0x0102 / preview=true / dispatch=null`。

## 与交接文档第 14 节的阶段对应

- 阶段 A：进行中。协议、校验、跟踪、无标定失效关闭、图片/序列回放、类别表已落地；
  数据划分和训练指标沿用现有研究工作；已增加 map 坐标到障碍/候选层和节能路线
  预览的离线合同测试，但最终细分类模型未完成。
- 阶段 B：进行中。官方 OE 3.7.0 已在隔离 WSL 环境完成两个项目专用
  NV12/nash-e/O2 HBM：
  垃圾检测 SHA-256 `221667...d37c`，ROADWork 障碍物分割 SHA-256
  `ac559d...69b9`；二者均由板端 DNN 3.13.6/HBRT 4.7.5 实际加载。垃圾模型已在
  TACO/ROLID 完整 validation/test 上形成低门槛预测与只用 validation 的冻结阈值；
  ROADWork 已在 64 张冻结 validation 上验证框与掩膜，但没有独立 test，且动态障碍
  召回不足。另从 D-Robotics 官方 Model Zoo 取得与 S100P 匹配的 Nash-M YOLO11n
  COCO80 HBM（SHA-256 `d85ac8...f1625`），只解码 person/vehicle/animal 对应通道，
  与 ROADWork 静态分割组成平地障碍融合后端。当前结论仍是可作候选/辅助占据证据，
  不能作碰撞安全或目标车精度声明；该通用模型为 AGPL-3.0，商业发布前必须另行完成
  许可证审查或替换为许可合适的等价模型。
  2026-09-10 另新增 YOLO11s 单类垃圾候选：使用 64 张 train-only 图量化为 Nash-M/NV12/O2
  HBM，已经在 S100P 上完成 TACO 201 张、RoLID 1201 张完整 validation 和 Qwen 并发回放；
  该候选仍位于非活动 `vision_022`，生产软链接保持 `vision_020`。
- 阶段 C：真实硬件验收已进入单链路 bring-up，但尚未出流。已完成 V4L2 三路目标数据采集、
  软件时间配对、断流重连和哈希审计入口；实测 J2100 Port A 可锁 GMSL2，并由只读
  `DEV_ID=0xC8` 确认为 MAX96717F Rev 6。Port A 物理料号、Sensor/ISP、其他端口、原生流、
  同步、标定和定位仍待确认；未产生目标相机帧，不能将链路锁定误报为相机已经接通。
- 阶段 D：未开始。当前仅有独立进程内的离线桥接实现与预览合同；尚未作为 APP、
  ROS 2 或任务服务部署。
- 阶段 E：未开始。真实底盘/CAN/ACK 尚未接入。

### 2026-09-09 S100P 平面场景实测结论

- 垃圾 HBM 在 validation 上满足双域召回不低于 50% 的候选阈值为 `0.005`，但精度仅
  TACO 22.8%、ROLID 10.1%；它只能生成疑似目标，必须时序确认和二次精筛。跨域
  最差 F1 最优阈值为 `0.072`，validation 精度约 62.9%/58.6%，召回约 36.9%/38.8%。
  用 validation 冻结的 `0.005` 应用于 test 后精度约 20.5%/9.6%、召回约 56.4%/57.9%。
- 地图桥现强制执行双工作点：`0.005` 只进入有 TTL 的搜索候选层；分数至少 `0.072`
  才可能在时序命中、有效地面坐标、可清扫面、容量和危险检查全部通过后晋级为规划
  目标。`0.072` 完全由 validation 冻结后应用于未参与选阈值的 test：TACO
  P/R/F1=61.54%/42.18%/50.05%，ROLID=56.67%/34.57%/42.95%。证据为
  `evidence/litter_hbm_frozen_0072_promotion_test_evaluation_pad114.json`；它仍不是目标车
  精度，真实自动晋级还必须由目标相机独立集重新冻结。
- 清扫目标晋级不再信任调用方单独传入的 `hazard_clear` 布尔值。地图桥会在候选目标
  半径外再加入 0.4 m 净空，以 0.62 占据概率阈值复查静态、动态和动态预测层；净空圆
  越出局部地图也按未知区域拒绝。测试覆盖了调用方谎报安全但目标紧邻静态障碍的情况，
  该候选不会进入清扫路线。
- 障碍物 HBM 沿用浮点阈值会使静态框召回降至 8.5%、动态召回为 0。量化 validation
  诊断中，静态最高 F1 阈值 `0.065`（P=46.0%、R=33.4%），动态为 `0.03`
  （P=24.7%、R=18.4%）；动态类在现有推理下限 `0.01` 仍无法达到 50% 召回。
- 通用 COCO 动态障碍头在同一 64 张 ROADWork validation 上按类别无关框匹配诊断：
  阈值 `0.05` 时 P=8.15%、R=50.94%，最佳 F1 阈值 `0.4` 时 P=21.40%、R=28.77%、
  F1=24.55%。它提高了动态候选召回，但 validation 已用于选阈值且标签域并不完全一致，
  因而只作 person/vehicle/animal 候选；还需目标车独立 test 与人工误报复核。
- 障碍物 1000 帧与 §15.3 Qwen、§15.4 SenseVoice 并发时约 14.96 FPS，BPU 推理
  P99 47.38 ms、端到端 P99 163.27 ms；采用容量 1 的最新帧队列，旧帧直接丢弃。
  `cleaner-ai` 17/17 通过、8 场景 `errors=[]`、音频得到 `0x0402` 预览信封、
  `NRestarts=0`。以上均不授权运动。
- 垃圾与障碍两个 HBM 同时常驻、每周期各推理一次的 500 周期实测，在一轮完整 Qwen
  8 场景请求重叠期间达到 7.79 双模型周期/s（15.57 次模型任务/s），周期 P99
  249.82 ms。开发阶段据此采用障碍优先 10 Hz、垃圾 5 Hz 的错峰策略；这是单路公共
  图片回放结果，未覆盖三路解串、畸变校正、真实曝光或视频拷贝开销。
- 新融合路径让 ROADWork 只解静态通道、COCO 只解人/车/动物通道，并按用户给定的
  简化边界把静态实例限制为每帧最高分 24 个，运行阈值固定为静态 validation 最佳
  F1 的 `0.065`。静态分割、通用动态检测和垃圾检测三 HBM 在 Qwen 进程持续存活时
  完成 300 周期/900 次 HBM：9.49 周期/s、28.47 次模型任务/s，周期 mean/P95/P99
  为 105.39/139.99/143.99 ms；`cleaner-ai` NRestarts=0。此结果将单路开发基线设为
  7.5 Hz（保留约 20% 余量），仍未覆盖三相机并发，不能据此决定实车最高速度。
- pLitterStreet 四类细分 ONNX 已用 40 张 train-only 标定图编译为 Nash-M/NV12/O2
  HBM（SHA-256 `8d8258...26e5`），板内单图 30 次回放为 51.19 FPS，Qwen 进程前后
  均存活且 `cleaner-ai NRestarts=0`。但完整 46 张 validation 的量化结果明显退化：
  诊断工作点微平均 P/R/F1=40.58%/18.54%/25.45%，plastic/pile/face-mask/bin 的召回
  分别只有 16.13%/28.57%/28.57%/33.33%，四类均未达到预先固定的 50% 门槛。
  因此 test 保持封存，模型拒绝进入调度、地图、垃圾晋级和 bin 障碍层，仅保留为研究
  产物。编译、单图冒烟与完整阈值曲线见
  `config/plitterstreet_candidate_hbm_candidate_v1.json`、
  `evidence/plitterstreet_candidate_nashm_smoke_active_qwen_30.json` 和
  `evidence/plitterstreet_candidate_hbm_validation_thresholds_v1.json`。
- 后续量化诊断确认并不存在重复归一化；按 D-Robotics PTQ 的 `default` 搜索改用
  `max-percentile=0.99995` 后，640 HBM 的 validation 微平均 F1 提升到 0.5284，四类
  validation 召回门均通过。但使用冻结阈值的一次性 test 仅有 P/R/F1=
  0.3474/0.3793/0.3626，因此仍禁止部署、反向调参、写地图或晋级清扫目标。
- 另一个在 test 打开前已经完成训练的 960×960 候选也按相同 40 张 train-only 图与
  `default` 量化完成。其 validation P/R/F1=0.5226/0.5364/0.5294；冻结 test
  P/R/F1=0.3636/0.4598/0.4061。它在 Qwen 进程持续存在时完成 100 次板端推理，
  端到端 21.29 FPS、均值 46.41 ms、p99 46.91 ms，BPU 推理均值 2.93 ms。
  虽然 test F1 比 640 高约 0.0435，精度仍不足以启用；960 只登记为低频、非安全关键
  研究候选，不进入持续障碍路径。完整哈希绑定与禁用策略见
  `config/plitterstreet_hbm_default_candidates_v2.json`。
- 当前场景边界进一步收敛为公路、人行道、广场等近似平整硬质地面。复杂地表语义、
  草地/碎石/坡面精细分类不作为本阶段验收项；但人、车辆、路障、柱体、垃圾桶等潜在
  障碍仍必须走独立障碍占据层和车辆外形膨胀，垃圾细分类模型不得替代碰撞安全证据。
- 地图只维护二维障碍占据、膨胀安全代价、动态障碍超时和垃圾候选。垃圾不得清除
  free-space；缺标定、过期或未知区域保持占据/停车。车辆运动必须额外集成近距雷达、
  超声、触边或同等级独立碰撞链路，并完成制动距离验证。
- 路线层新增独立速度治理器，把最坏一帧采样等待、视觉 P99、观测年龄、控制延迟、
  制动减速度、固定安全余量和动态障碍迎面速度放入同一个停车距离不等式并解析反解
  巡航上限。路线预览会把内部所有速度裁到该上限，并以 SHA-256 将完整速度决策绑定
  到计划身份；距离缺失或观测过期时拒绝生成非零路线。当前 `7.5 Hz / 143.99 ms`
  来自单路公开图回放，`0.15 s / 0.8 m·s⁻²` 仍是未标定工程占位值，所以相机标定、
  三路感知、目标车制动曲线和独立碰撞传感器任一未通过时，对控制器公布的速度上限
  强制为 `0 m/s`，只保留工程预览值，绝不授权运动。
- 速度包络证据覆盖 0.6--8.0 m 障碍距离、0/0.8 m/s 障碍闭合速度，并自动断言距离
  增大时速度上限不下降、闭合障碍不提高上限、非零速度的停车距离不越界；若靠近中的
  障碍已侵入安全反应区，零车速也是唯一输出。观测年龄超过 0.25 s、
  距离不可用或目标车四项门禁未通过时均强制 `0 m/s`。证据为
  `evidence/speed_envelope_flat_ground_candidate_v1.json`；其中控制延迟和制动曲线仍是
  工程占位值，所以这只是可复核的软件安全合同，不是实车速度许可。
- 在确定性四垃圾点路线基准中，能耗目标束搜索相对宽度 1 的贪心近似基线将路径缩短
  18.58%、估算能耗降低 18.13%。另一个膨胀占据测试中，直线路径被 2 m 宽静态障碍
  截断，规划结果横向绕行 1.85 m，所有平滑线段均未穿过膨胀障碍。该结果只证明搜索
  和碰撞栅格合同，不是目标车实测耗电；控制原语继续全部扣留。证据为
  `evidence/route_efficiency_synthetic_candidate_v3.json`。

### 2026-09-10 YOLO11s 与 EXEED/GMSL2 增量结论

- 选定训练 epoch 13 的 YOLO11s 单类 `litter` 权重（SHA-256
  `ba7ef0...60ff`），导出固定 `1×3×640×640` 的 opset 11 split-head ONNX
  （SHA-256 `46331c...c8e3e`）。12 组 PyTorch 原头、split head 与 ONNX 数值比对全部通过，
  最大绝对误差约 `3.05e-5`。
- 只用 32 张 TACO train 与 32 张 RoLID train 图片完成 PTQ，编译为 Nash-M/NV12/O2 HBM
  （SHA-256 `377950...bb2b7`，14,225,496 bytes）。编译器给出的单核 BPU 估算
  `1.3373 ms / 747.8 FPS` 仅用于算子编译诊断，不能当作板端端到端性能。
- S100P 单模型 300 次公共图片回放为 70.74 FPS，端到端 mean/P95/P99 为
  13.90/21.60/21.78 ms；与现有 Qwen 三轮语义验收并发的 800 次回放为 43.35 FPS，
  mean/P95/P99/max 为 22.82/47.29/47.70/145.19 ms。三轮各 8 个 Qwen 场景均
  `errors=[]`、只生成预览，服务前后存活、`NRestarts=0`。这些是 6 张公共图片循环，
  未包含三路相机采集、去畸变、跟踪、定位、障碍融合或规划。
- HBM 在固定阈值 `0.22` 的完整 validation 上：TACO P/R/F1=
  0.5930/0.4629/0.5199，RoLID=0.7574/0.3924/0.5170。使用推理下限 `0.001` 以上预测
  计算的 101 点 AP 下界为 TACO mAP50/mAP50-95=0.4832/0.3430、RoLID=
  0.5156/0.1745；它与 Ultralytics/COCO 输出不能直接互换。
- 只用 validation 选择并满足双域 recall 不低于 0.50 的候选阈值为 `0.146`：TACO
  P/R/F1=0.5353/0.5016/0.5179，RoLID=0.6493/0.5010/0.5656。该阈值适合先进入有 TTL、
  时序确认和可达性复核的垃圾候选层，不得绕过目标车独立集、定位和障碍门禁直接生成
  运动命令。模型与证据清单见主机
  `output/deployment/taco_rolid_balanced_clean_yolo11s_640_nashm_v1_default/candidate_deployment_manifest.json`；
  大预测文件只保留在板端 `vision_022/evidence`，避免占用 H 盘。
- 冻结 `0.146` 后一次性应用于此前未参与选择的 test：TACO 216 张的 P/R/F1=
  0.5323/0.4921/0.5114，RoLID 2373 张为 0.6700/0.4737/0.5550。两域 recall 均略低于
  预声明的 0.50 门槛，因此候选保持未激活；禁止根据本次 test 再降低阈值。下一次阈值
  选择只能使用目标相机新采集数据的 train/validation 部分，目标相机 test 继续封存。
  完整预测只在板端
  `vision_022/evidence/taco_rolid_yolo11s_hbm_frozen_test`，主机清单只保存指标与哈希。
- 摄像头三层候选参数已经登记，但只有 Port A 的 GMSL2 与 MAX96717F 身份属于实测。
  MAX96717F 官方速率为 3 Gbps 前向、187.5 Mbps 反向；`187.5 kbps` 和为该器件配置
  6 Gbps 都不正确。ISX031 候选在写 Sensor 别名 `0x1B` 的 `0x8A01` 时失败，IMX623 LCE
  候选在 `0x9C0C` 访问失败，所以两者都不能用于声明 Port A Sensor 已识别或已经出流。
  当前通用 DTS/RX4 路由不是首要阻塞点；应先获得 J2100 A/B/C/D 到料号/方位的实物映射，
  以及供应商 reset/MFP、I2C alias、mode 与 stream-on 表，再逐路验证。
- 为避开 LR-ASPP/MobileNetV3 的 SE 量化故障，另训练了仅使用 MobileNetV2、标准
  Conv/BN/ReLU 与固定 Resize 的 384×640 二类叶片覆盖模型。FP32 公共序列留出 F1 为
  0.2443；ONNX 12 张冻结样本约 295 万像素在阈值 0.70 上零分歧。Nash-M HBM
  （SHA-256 `3afe4f...de039`）接口和板端执行均通过，但固定阈值的 INT8 留出 F1 仅
  0.0872；只用 validation 选择阈值 0.19 后，留出 F1 也只有 0.1431。这证明退化不只是
  阈值漂移，候选拒绝进入标注、地图、规划和生产。机器可读判定见
  `config/optional_leaf_coverage_mnv2_fpn_candidate_v1.json` 与
  `evidence/leaf_mnv2_fpn_candidate_decision_20260910.json`。下一次有效精度迭代优先依赖
  目标相机真实分组数据；QAT 只能作为研究分支，不能替代实车验收。
- 又验证了只使用标准 Conv/BN/ReLU/残差连接的 ResNet18-FPN，排除深度卷积、SE、
  HardSwish 和 ReLU6 对浮点泛化判断的干扰。模型在只用于选择的 15 张 validation 上 F1=
  0.5301，但冻结阈值 `0.40` 后，在隔离序列的 17 张 holdout 上 F1 仅 0.1980、recall=
  0.1153，低于已经拒绝的 MobileNetV2-FPN 浮点 holdout F1=0.2443。因此在 ONNX/HBM
  之前停止，避免为不能泛化的浮点模型消耗板端编译和测试时间；它同样禁止进入标注、地图、
  规划和生产。机器可读判定见 `config/optional_leaf_coverage_resnet18_fpn_candidate_v1.json`
  与 `evidence/leaf_resnet18_fpn_candidate_decision_20260910.json`。
- 四路推理预算现固定为障碍 `左/前/右/后=3/8/3/4 Hz`、垃圾搜索 `1/3/1/1 Hz`，合计最多
  24 次模型作业/秒；各路采集可以是 24 FPS，但只保留长度 1 的最新帧槽，拥塞时丢旧帧。
  前路 8 Hz 配合“相邻障碍推理间车辆位移不超过 0.10 m”的候选合同，导出最高支持速度
  `0.8 m/s`。调度报告只有在车速时间戳新鲜且 `speed<=0.8 m/s` 时才给出
  `obstacle_spatial_sampling_met=true`；车速缺失为 unknown，过期或超限为 false。该字段必须
  由外部控制安全门禁 fail-closed 使用，调度器本身不发送运动命令，也不能替代制动曲线、
  独立近障传感器或目标车实测。板端候选全量回归为 189 passed、3 skipped，生产链接仍为
  `vision_020`；证据见 `evidence/regression_section15_2026-09-10_scheduler_speed_gate.json`。
- 为提高单类垃圾检测，使用原 epoch13 继续做了 12 轮低学习率微调；训练环境锁定
  Ultralytics 8.4.21、PyTorch 2.11.0+cu128、Polars 1.44.2。严格分域 validation 选出
  新训练的 `epoch11.pt`（SHA-256 `ce020d...4f54`），TACO/RoLID mAP50-95 为
  0.36756/0.20419，最差域相对旧基线 0.19294 提高到 0.20419。只用 validation 冻结
  置信度 0.30 后，TACO P/R/F1=0.6339/0.5000/0.5591，RoLID=
  0.7322/0.5124/0.6029。
- 冻结后一次性打开公共 test：TACO P/R/F1=0.6498/0.4728/0.5473，RoLID=
  0.7286/0.4897/0.5857。两域 F1 比旧候选提高，但 recall 仍未达到预声明的各域 0.50，
  因而候选保持未激活，test 不用于再次调阈值。为避免增加板内重复件，目前不为该未过门槛
  权重编译 HBM；保留旧 HBM 仅作公共回放候选。下一次有效精度迭代必须使用最终安装相机的
  新 train/validation，并继续封存其独立 test。主机证据为
  `output/evaluation/taco_rolid_balanced_clean_yolo11s_finetune12_v2_retry1/frozen_evaluation_summary.json`。

## 持续回归

HBN 原生采集适配已先冻结无端口假设的 NV12 帧接口，见 `docs/HBN_CAPTURE_IPC.md` 与
`cleaner_vision/hbn_frame_ipc.py`。一个原生 helper 将统一拥有 MAX96712/VIN/ISP/VPS，
避免三路 Python 进程重复初始化同一解串器；IMX623 RAW12 和 ISX031 YUV422 都在原生
流水线内归一化为 NV12。当前只完成严格 IPC 和 Python 适配，不能误报为相机已经出流；
真实 helper 的 profile 绑定仍等待 J2100 端口与零件号的实物映射以及供应商初始化表。
`HbnCameraTopology` 进一步把 J2100 A/B/C/D、物理料号/角色、已安装插件 extra_mode、
link/VC、归一化 NV12 与稳定流证据绑定。未验证模板能被审计读取，但不能取得单路 probe
或三路 capture 资格；测试夹具中的端口分配不构成实物结论。
`cleaner-vision-hbn-preflight` 将该拓扑作为候选 HBN 服务的启动前门禁：audit 只读检查
不等于采集通过，probe 与三路 capture 条件不满足时返回退出码 2。当前模板必须拒绝
capture；只有实物端口收据、逐路稳定流和同步偏差实测都写入严格拓扑后才可能通过。
系统中只新增了未安装的 systemd drop-in 示例，没有修改或启动生产服务。
板内 `hobot-multimedia-dev 4.0.5-20260317191728` 的真实 HBN ABI 已完成编译链接检查。
新增的 C vnode 适配器从既有 NV12 vnode 零临时拼接地转发 Y/UV 两个 plane，并保证
成功取得的帧在协议、socket 或释放错误路径上仍执行一次 release。它尚不创建相机或
vflow，因此不能误报真实出流。三路地图融合新增最新帧 triplet 门禁，只接受共同的
VIN 纳秒时间域和不超过 20 ms 的实测偏差；单路障碍检测不等待 triplet。
已将 D-Robotics 官方 `hobot_mipi_cam` develop 提交
`3583aa0e250fff46bf3236d691bb72c12d4f857b` 的 5.9 MiB 浅克隆转存到板内
`/opt/cleaner-vision/sources/hobot_mipi_cam`，主机临时副本已删除。官方 S100/ISX031 双路
示例证明物理 link 0/3 可以映射为 pipeline-order VC0/1，故拓扑现严格校验
`J2100_A/B/C/D -> link 0/1/2/3`，同时保留 VC 为独立的实测字段。上游 `extra_mode=14`
与当前 BLDCAS 候选 `extra_mode=12` 不等价，参考源码未安装、未启动、未获得运行授权。
新增 `cleaner-vision-capture-hbn` 作为三路实机目标域数据入口：它只接受通过 capture 门禁的
拓扑，默认 2 组/秒、上限 24 组/秒，以整组三帧为单位做曝光、清晰度和近重复筛选，原子
保存 JPEG、VIN 时间戳和 SHA-256，并能直接接入既有按路线组划分的数据清单生成器。该入口
显式拒绝下位机命令 socket，所有输出保持仅数据采集状态，不授予定位、地图写入或运动。
候选板内现同时包含多路线采集合并、元数据划分和 HBM 预标注工具。合并器新增剩余空间
门禁，默认预留 2 GiB，避免把 15 GiB 左右的当前板载余量耗尽；两条合成 HBN 路线已经
贯通“三元组采集→固化→哈希复制合并”，但这不替代目标车真实数据或人工复核。

主机现有系统：

```powershell
$env:PYTHONPATH='H:\000s100p\01'
python -m unittest discover -s H:\000s100p\01\tests -v
```

新视觉模块：

```powershell
$env:PYTHONPATH='H:\00000shijue\s100p_cleaner_vision\vision'
python -m unittest discover -s H:\00000shijue\s100p_cleaner_vision\vision\tests -v
```

恢复 RNDIS 后按交接第 15 节依次运行板端 17 项测试、健康检查、8 场景语义验收和
WebSocket 音频验收；不跳过、不用文件存在替代真实输出。
