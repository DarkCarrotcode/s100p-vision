# cleaner-vision（独立视觉进程，阶段 A）

本目录是准备同步到 `H:\000s100p\01\vision` 和板端
`/opt/cleaner-vision/current` 的独立实现。它不导入、不修改
`cleaner_ai`，也不会向 `/run/cleaner-mcu/command.sock` 发送数据。

当前已经实现的范围：

- `cleaner.vision-detections/1.0` 严格数据类、校验和 JSON 序列化；
- 类别感知的低开销 IoU 跟踪器，连续帧提供稳定 `track_id`；
- 无标定时强制 `position.valid=false` 的失效安全定位边界；
- bbox 与向后兼容的可选像素/归一化 polygon 标注；落叶 polygon 强制用同帧、外侧
  上下文环评估可清扫硬质路面，门失败仍保留诊断标注但不写垃圾地图；缺 polygon 或
  图像边缘上下文不足均失败关闭；
- 专用 Unix Datagram 元数据发布器（不发送图片）；
- 可选 Ultralytics 后端，用于 PC 离线图片回放；
- S100P HBM 图片回灌后端，复用已测试的 Y/UV 两平面解码器，并分别记录预处理、
  BPU runtime 调用和后处理时间；
- 队列长度为 1 的自适应四角色调度器，并支持可选低频落叶覆盖第五角色：障碍优先，超载先停落叶、语义细分和表面模型，
  再降低通用垃圾搜索频率，不降低障碍模型配置频率；
- 共享同一 BPU 预算的四相机调度器：左前/正前/右前/车尾各自只保留最新帧；四路障碍
  优先于垃圾搜索，转弯时正前与转向侧优先、倒车时车尾优先；高速、车速过期或持续超载
  时先停非正前垃圾搜索，且每个决策固定 `motion_authorized=false`；
- 独立 `cleaner-interboard` UART 桥：只允许既有 cleaner-ai 的五个受控 API 路由，以
  64 KiB 上限、CRC32、`request_id` 去重、ACK/重试传递 APP 请求和
  `cleaner.lower-command/1.0`；串口未注册或命中控制台时启动前失败关闭；
- 多模型离线进程可读取逐帧、哈希可追溯的 `--speed-trace` JSONL，把记录的车速采样年龄
  重绑定到回放单调时钟；缺帧、跳号、未知字段、非有限值和超出开发速度上限均失败关闭；
- 只接受已验证 `map` 坐标的障碍/垃圾地图桥：缺少相机原点时仅写障碍端点，绝不
  伪造沿途自由空间；
- 版本化地面交点定位器：同时校验相机内外参、独立控制点误差、采集分辨率和单调
  时钟位姿插值，任一门失败即保留 `position.valid=false`；
- 可在板内独立运行的 RANSAC 平面 PnP 外参标定器：严格分离拟合点与验证点，审计内点、
  覆盖和逐点米制误差；只有 `target_vehicle` 且全部门通过才发布哈希绑定、不可覆盖的
  `camera→base_link` 文件，任何报告仍不直接授权地图或运动；
- 可在板内从互斥棋盘格目录求 Brown-Conrady 或 OpenCV fisheye 内参与去畸变矩阵：逐图
  绑定 SHA，要求原生尺寸一致，并以独立视角 P95/max、全画面覆盖和人工复核共同控制发布；
- 候选垃圾的独立三门晋升和节能绕障路线预览；一次规划可原子导出同一 `route_id`/完整
  计划 SHA 绑定的路线摘要、控制原语和 `follow_route / 0x0103` 预览，固定
  `execute=false / confirmed=false / motion_authorized=false / dispatch=null`；
- 相机节点和 D-Robotics/ROS 工具链只读探针；
- 仅面向数据集留存的三路 V4L2 采集器：物理方位、链路、原生流和设备节点全部核验后才
  启动，按采集完成单调时钟有界配对，丢弃过时帧并保存配置快照、逐图及清单 SHA-256；
- 目标类别表、负样本表和当前单类模型合同；
- 目标车分组划分的人工复核冻结器：重新计算 `/2` 数据指纹与全部元数据覆盖门，
  拒绝 capture-group 泄漏、预分配源数据、来源漂移、缺少复核人和任何资格/运动冒领，
  并发布新的不可覆盖数据 lineage；
- 标准库 `unittest` 回归。

当前已经完成新 YOLO11s 单类垃圾候选的 S100P HBM 编译、完整公开 validation、
validation 冻结阈值后的一次性 test 和 Qwen 并发回放。冻结 `0.146` 在 TACO/RoLID test
上的 recall 为 0.4921/0.4737，未通过双域 0.50 门，因此候选保持未激活；目标相机精度、
三路实时吞吐、SenseVoice 同时并发、长时间稳定性和功耗仍待真实流验证。

当前**没有实际完成或证明**：目标车真实摄像头出流/三路同步采集、相机标定、
`base_link/map` 定位、APP 视觉接口、ROS 2 topic、真实下位机执行。建议协议不是
现成功能。

## 主机测试

```powershell
$env:PYTHONPATH='H:\00000shijue\s100p_cleaner_vision\vision'
python -m unittest discover -s H:\00000shijue\s100p_cleaner_vision\vision\tests -v
```

## 只读硬件探针

在板端同步代码后运行：

```bash
PYTHONPATH=/opt/cleaner-vision/current \
  python3 -m cleaner_vision.probe --pretty
```

探针只读取 `/dev`、`/sys`、PATH、Python 模块和 ROS 安装状态；不安装软件，
不切换 ION，不重启服务。

## 三路目标数据采集（相机核验完成后）

`cleaner-vision-capture-v4l2` 已实现为独立、有界的数据采集入口。它要求三路物理方位、
链路、原生宽高/FPS/格式及 `/dev` 采集节点均已实际核验；当前随库模板故意不合格，
所以在现有无相机状态会失败关闭，不能直接运行。完成逐路 bring-up 后，复制模板形成一份
新的实测配置，再执行：

```bash
PYTHONPATH=/opt/cleaner-vision/current \
  python3 -m cleaner_vision.v4l2_capture \
  --rig /data/cleaner-vision/calibration/exeed_three_camera_verified.json \
  --output /data/cleaner-vision/captures/route_001 \
  --duration-s 600 --bundles 18000 --jpeg-quality 95
```

输出目录不可覆盖；每组三路 JPEG 都绑定 camera/channel、序号、采集完成单调时间和
SHA-256，`rig_preset.json` 是本次配置的精确快照，`bundles.jsonl` 的哈希写入
`capture_report.json`。这里的时间戳是各路 `read()` 完成后的板端单调时间，不冒充传感器
硬件同步时间。报告固定声明 `localization_qualified=false`、`map_write_allowed=false`、
`motion_authorized=false`；它只为真实数据集、标定和同步诊断提供输入。

确认一次采集的场次、路线和真实环境标签后，再生成现有训练链能够直接接受的清单：

```bash
PYTHONPATH=/opt/cleaner-vision/current \
  python3 -m cleaner_vision.target_capture_manifest \
  --capture /data/cleaner-vision/captures/route_001 \
  --session 2026-09-09-am --route plaza-a \
  --conditions 晴天,干燥,铺装广场
```

转换器会重新计算配置、原始 JSONL 和每张 JPEG 的哈希，并核验每路序号、时间单调性和
三路 pairing skew。整次三相机录制作为一个不可拆分的 `capture_group`，每张图另带
`physical_camera_role`，避免同一时刻的左/中/右画面落入不同 train/val/test 集。首次生成
固定为 `split=unassigned`；冻结分组前不得训练，冻结 test 后不得预标注、主动学习或调阈值。

HBN 三路稳定出流后优先使用 `cleaner_vision.hbn_dataset_capture`，它读取专用 HBN NV12
socket 的 VIN 硬件时间戳，整组三帧执行曝光、清晰度和近重复门禁；默认保存 2 组/秒，
最大允许 24 组/秒。单次路线完成后仍使用上面的 `target_capture_manifest` 固化为一个
不可拆分 capture group。多次、跨日期和跨路线的采集在板内依次运行：

```bash
cd /opt/cleaner-vision/releases/20260909_vision_022
PYTHONPATH=. python3 tools/merge_vehicle_captures.py \
  --manifest /data/cleaner-vision/captures/route_001/dataset_manifest.json \
  --manifest /data/cleaner-vision/captures/route_002/dataset_manifest.json \
  --output /data/cleaner-vision/datasets/target_v1_merged \
  --minimum-free-gib 2

PYTHONPATH=. python3 tools/plan_vehicle_capture_splits.py \
  --capture-manifest /data/cleaner-vision/datasets/target_v1_merged/dataset_manifest.json \
  --output /data/cleaner-vision/datasets/target_v1_split_proposal.json \
  --group-splits-output /data/cleaner-vision/datasets/target_v1_group_splits_PROPOSAL.json
```

合并器先计算全部图片复制量，并要求复制结束后至少保留指定空间；不足时在建立临时目录前
失败，防止板内磁盘被数据集合并填满。合并仍采用独立文件副本而不是硬链接，避免后续修改
原始采集目录时静默改变已合并数据。划分程序只读取哈希绑定的场次、路线、环境条件等元数据，
不看图片或标注；输出是需要人工确认的 proposal，不会自行宣称 test 已冻结。

人工逐组核对场次、路线、天气和 B/C 左右标记后，使用同一**完整 proposal JSON**冻结数据
lineage。不要只复制 `group_splits` 子对象，也不要直接编辑源 `dataset_manifest.json`：

```bash
cd /opt/cleaner-vision/releases/20260909_vision_022
PYTHONPATH=. python3 -m cleaner_vision.target_split_freeze \
  --capture-manifest /data/cleaner-vision/datasets/target_v1_merged/dataset_manifest.json \
  --split-proposal /data/cleaner-vision/datasets/target_v1_split_proposal.json \
  --output /data/cleaner-vision/datasets/target_v1_frozen_manifest.json \
  --reviewer operator_name
```

冻结器把源 capture 和 proposal 的 SHA-256、复核人、每组唯一 split、测试元数据覆盖及新
数据指纹写入产物，并拒绝覆盖旧文件。测试集至少需要 1000 帧、10 个独立采集组、3 个
场次、3 条路线；逆光、湿地、落叶堆和阴影各至少 50 帧且来自 3 个采集组。冻结完成仍
只表示数据隔离成立，不表示模型已在目标车上合格；test 在隔离人工真值签核前仍禁止模型
推理，训练、主动学习、阈值选择和 checkpoint 选择永远不能读取 test。

三路出流后，`cleaner_vision.multi_camera_scheduler.MultiCameraComputeScheduler` 应位于
HBN 帧适配器与各 HBM 后端之间。它不是三个独立调度器：三路共享一个
`maximum_jobs_per_cycle`，避免每路都假定独占 BPU。相机可以先尝试采集 24 FPS，但默认
推理基线仅为三路障碍 4/8/4 Hz、三路垃圾搜索 2/4/2 Hz，总计约 24 次模型任务/秒，
不是每个模型各跑 24 FPS；这些值必须由真实三路帧、Qwen、SenseVoice、DDR/ION、温度和
掉帧数据替换。每路只有一个 latest-frame slot，旧帧被新帧
替换；超过 150 ms 的帧不进入推理。正偏航角速度表示左转并提高左前优先级，负值表示右转；
真实接入前必须确认车辆坐标系符号。车速超过 0.60 m/s 或车速样本过期时，侧向垃圾搜索
先被抑制，障碍请求频率按每次最多前进 0.10 m 的占位约束提高。该约束尚无制动标定，不能
据此授权速度。

正前障碍当前只有 8 Hz，因此按上述 0.10 m 空间采样约束计算，开发 profile 的正向速度
上限是 0.8 m/s。调度器显式输出 `obstacle_spatial_sampling_met` 和
`maximum_front_supported_speed_mps`；未知、过期或超过该上限的车速不能通过外部运动门禁。
总 BPU 吞吐足够并不等同于制动或高速安全已经验证。

## PC 离线图片回放

Ultralytics 是开发机可选依赖，不应安装进 `/opt/cleaner-ai/python`：

```powershell
python -m cleaner_vision.cli image `
  --model H:\00000shijue\models\s100p\sanitation_litter_yolo11n.pt `
  --image H:\path\frame.jpg `
  --output H:\path\event.json
```

输出中的位置默认无效。只有后续接入版本化标定、深度或同步 TF 后，定位模块才可
产生 `base_link/map` 坐标。

多模型录制数据回放可额外传入一帧一条的车速证据。先验证示例：

```powershell
python -m cleaner_vision.speed_trace `
  H:\00000shijue\s100p_cleaner_vision\vision\config\replay_speed_trace_example_NOT_VEHICLE_VALIDATED.jsonl
```

然后在 `cleaner-vision-multimodel` 后附加 `--speed-trace <jsonl>`。协议和限制见
`docs/speed-evidence.md`；该入口只服务离线回放，真实 ROS 2/车辆总线速度输入仍未实现。

## S100P HBM 图片回灌（生成 HBM 后）

以下是阶段 B 的运行入口；实际已验证模型与证据哈希以候选清单和 evidence 报告为准，
该示例本身不构成目标相机或车辆运动验收：

```bash
export CLEANER_VISION_BACKEND=s100p-hbm
export CLEANER_VISION_MODEL=/opt/cleaner-vision/releases/20260909_vision_022/models/taco_rolid_yolo11s_640_nashm_v1_default/taco_rolid_yolo11s_detect_640_nv12.hbm
export CLEANER_VISION_CLASS_TABLE=/opt/cleaner-vision/releases/20260909_vision_022/config/classes_runtime_oneclass_v1.json
export CLEANER_VISION_INPUT=/opt/cleaner-vision/replay
export CLEANER_VISION_CONFIDENCE=0.146
export CLEANER_VISION_NMS_IOU=0.55
export CLEANER_VISION_HBM_SEGMENTATION=false
export CLEANER_VISION_LETTERBOX_PAD_VALUE=127
PYTHONPATH=/opt/cleaner-vision/releases/20260909_vision_022 python3 -m cleaner_vision.service
```

该入口会先校验 HBM 输入/输出合同和类别表。这里的 `0.146` 只是 validation 冻结后在
公开 test 未通过双域 0.50 recall 门的候选值，命令只供非活动 022 离线回放；不得据此
切换生产服务。它仍然只发布视觉元数据，不会安装 systemd 单元，也不会接触
`/run/cleaner-mcu/command.sock`。

单 HBM 的有界板端计时入口会把模型加载、预热、预处理、BPU runtime、后处理、
端到端吞吐、进程共存和资源快照分开记录；报告固定不授权地图或运动：

```bash
PYTHONPATH=/opt/cleaner-vision/current python3 -m cleaner_vision.single_model_benchmark \
  --model /opt/cleaner-vision/models/sanitation_litter_yolo11n_640_nv12.hbm \
  --input /opt/cleaner-vision/replay/hbm_smoke_taco \
  --input /opt/cleaner-vision/replay/hbm_smoke_rolid \
  --class-name litter --confidence 0.11 --nms-iou 0.55 \
  --letterbox-pad-value 114 \
  --warmup 5 --iterations 100 \
  --require-process cleaner-ai \
  --output /opt/cleaner-vision/evidence/litter_hbm_smoke.json
```

为避免依赖主工作区或污染 `cleaner-ai`，阶段 B 所需的 HBM 预处理/解码代码以
最小子集随本目录打包。来源文件和 SHA-256 见
`config/vendor_runtime_provenance.json`；测试会阻止文件漂移。板端仍必须实际具备
`numpy`、OpenCV 和 `hbm_runtime`，是否具备由只读探针确认，不在现有环境中强装。

当前候选四模型、固定 SHA、角色、新 YOLO11s search HBM 以及仍未通过的验收门见
`config/candidate_model_set_v2.json`；`candidate_model_set_v1.json` 保留为旧 YOLO11n
历史合同，不应用于新回放。可在开发机复核所有源文件：

GOOSE 官方 ID 5 语义复核后增加了受限的落叶覆盖块候选，见
`config/optional_leaf_coverage_candidate_v1.json`。它只具备公开源域覆盖块预训练资格；
单片落叶、目标车精度、HBM、并发功耗和运动授权均仍为 false。五角色板端计划模板见
`config/board_benchmark_plan_five_role_TEMPLATE_NOT_VALIDATED.json`。该模板把外侧上下文
环的采样数、半径、hardscape 语义和两项门限作为必填、哈希绑定的运行合同；五角色计划
缺失这些字段或请求旧的 polygon 内采样时会在加载阶段失败。

主机真实图片可用 `cleaner-vision-leaf-onnx-replay` 同时运行哈希绑定的落叶与表面 ONNX，
输出 polygon JSON、接受/拒绝门证据和覆层图。现有可复核样例位于
`evidence/real_leaf_replay_spot_0005/`；该样例把 8 个路外斜坡候选全部拒绝，不能外推为
实车正例准确率。

批量入口 `cleaner-vision-leaf-onnx-batch-replay` 会复用已加载模型，并对清单中的真实图
生成逐帧 JSON/覆层和汇总。历史的 47 图 polygon 内采样证据在
`evidence/real_leaf_batch_47/`：表面门后正样本帧命中 6/23，负样本帧误触发 6/24。
当前语义已改为 polygon 外侧上下文环；旧 surface 在新采样下为 5/23、6/24。排除
fallen-leaf/gravel/soil 的 hardscape 实验头在 0.65 开发门下为 1/23、0/24，但唯一通过
项人工复核位于草地，仍未取得实车地图资格。配置与结论见
`config/experimental_hardscape_context_candidate_v1.json` 和
`evidence/surface_gate_semantic_correction_2026-09-08.json`。报告内主机 CPU 时延也不是
S100P 基准；共享双语义头因 leaf 留出指标回退已拒绝，参数减少不得当作板端性能结果。

```powershell
$env:PYTHONPATH='H:\000s100p\01\vision'
python -m cleaner_vision.model_set `
  H:\000s100p\01\vision\config\candidate_model_set_v1.json `
  --require-artifacts
```

四角色转换为 OpenExplorer INT8 HBM 后，使用
`config/board_benchmark_plan_TEMPLATE_NOT_VALIDATED.json` 生成板端计划，再运行
`python3 -m cleaner_vision.board_benchmark`。它同时加载四个角色、保留既有 Qwen 和
SenseVoice 运行状态并采样资源；模板占位 SHA 会使其主动拒绝运行，详细合同见
`docs/compute-scheduling.md`。基准报告本身不更新合格门，也不授权运动。

四模型的输出组合规则见 `docs/multi-model-fusion.md`：只允许同一采集帧的 bbox
进行 SEARCH/REFINE 匹配，surface 证据必须绑定 SEARCH track 和模型 SHA；障碍保持独立
地图层。融合结果仍缺容量和危险清除门，固定不能自动提升为可执行清扫目标。

障碍分割不再退化为一个 bbox 中心点。HBM polygon 的最低轮廓包络可经标定地面和同步
位姿投影为多个 map 接触点，严格配置会拒绝没有同帧足迹 sidecar 的障碍。算法和单目
边界见 `docs/obstacle-footprint-mapping.md`。

`all_artifacts_verified=true` 只说明源 ONNX 没有丢失或被篡改；报告仍固定
`deployment_eligible=false` 和 `motion_authorized=false`。

LostAndFound `road_hazard` nano 的固定形状研究候选见
`config/experimental_road_hazard_candidate_v1.json`。同一冻结权重在 RoadObstacle21
公共 validation 上，640×640 比 384×1024 多召回 5/45 个真值连通区且输入像素仅多
4.17%，所以只被选为第一 HBM/板端测量形状；640×1024 多召回 8/45，但输入像素多
66.67%，只作条件第二测量点。两者仍漏掉超过一半障碍，受非商业条款约束，保持禁用，
也不替换四角色集合中的主障碍模型。模型集合验证器会读取所有可选 manifest，并拒绝
未以 `disabled_` 开头的激活策略、缺失 manifest 或任何被改成 true 的资格门。

同一 640×640 模型的“全帧+左右半帧”三视图消融虽然也达到 21/45 连通区召回，
但理论量 28.8 GFLOPs、像素 F1=0.568，均劣于单次 640×1024 的 15.5 GFLOPs、
F1=0.616；它已写入研究 manifest 的 `rejected_runtime_strategies`，不会进入常驻或
条件上板计划。完整理由见
`evidence/road_obstacle21_tiled_inference_ablation_2026-09-08.json`。

## 离线地图和路线预览

`cleaner_vision.map_bridge.VisionMapBridge` 只融合 `position.valid=true`、
`position.frame=map`、置信度/时效/z 高度均过门的目标。当前单类模型的角色文件
`config/map_roles_runtime_oneclass_v1.json` 把 `litter` 明确限制在候选层，所以仅靠
模型输出不会产生清扫路线。

候选进入规划层还必须提供绑定最新 track、模型 SHA、采集时刻、定位方法和坐标的
`PromotionEvidence`，并同时证明：

1. 位于可通行表面；
2. 尺寸/类型在清扫机构能力内；
3. 非危险物且清扫路径安全。

随后 `build_energy_route_preview` 可生成包含距离、转向、时间和估算 Wh 的绕障路线。
需要同时审计直行/转向/清扫原语时使用 `build_route_planning_preview_bundle`：它只运行一次
规划器，从相同计划身份生成路线摘要、原语和现有 `follow_route / 0x0103` 预览请求；仍不
打开传输、不写 outbox、不授权运动。接口定义见 `docs/map-route-api.md`。

`config/camera_calibration_TEMPLATE_NOT_VALIDATED.json` 仅说明字段格式，其误差和验证
点数量故意不合格，加载器会拒绝。必须用目标车辆、最终相机分辨率和未参与拟合的
地面控制点生成正式文件，不能编辑模板数字后直接部署。

三路相机出流并完成去畸变内参后，使用
`cleaner_vision.ground_extrinsics_calibration` 在板内从实测地面控制点求完整
`camera→base_link` 外参。输入模板故意不可运行，详细采集、拟合/验证隔离、坐标约定和
命令见 `docs/TARGET_CAMERA_CALIBRATION.md`。
