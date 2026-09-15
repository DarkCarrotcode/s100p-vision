# 目标车视频、预标注与冻结验收闭环

## 1. 视频抽帧

每次采集必须提供稳定的 `session`、`route` 和 `camera-id`。同一段视频属于一个不可拆分的 `capture_group`；禁止把相邻帧随机分到 train/val/test。

```powershell
python tools/prepare_vehicle_video.py `
  --video D:\captures\route_day_dry.mp4 `
  --video D:\captures\route_backlight.mp4 `
  --video D:\captures\route_after_rain.mp4 `
  --video D:\captures\route_leaf_pile.mp4 `
  --output data\target_capture_001 `
  --session 2026-09-03-am `
  --route dongguan-route01 `
  --camera-id front `
  --conditions day,asphalt `
  --condition-map configs\vehicle_conditions_example.json
```

默认输出保持 `unassigned`。每个日期/班次和路线应单独运行一次抽帧，再合并为总清单；不要把多个日期伪装成一个 `session`。新采集指纹为 `sanitation-target-capture-fingerprint/2`，同时绑定图片、原视频哈希、capture_group、session、route、camera、split 和逐帧工况，修改任何来源字段都会改变指纹。

```powershell
python tools/merge_vehicle_captures.py `
  --manifest data\capture_20260903_route01\dataset_manifest.json `
  --manifest data\capture_20260904_route02\dataset_manifest.json `
  --manifest data\capture_20260905_route03\dataset_manifest.json `
  --output data\target_capture_001
```

合并器至少要求两份来源清单，逐图复核 SHA-256 后把图片复制到事务性暂存目录，全部成功才发布最终目录；它拒绝重复 image_id、相同图片内容、同一原视频被伪装成多个采集组、组内 split 冲突、路径逃逸、来源字段不完整以及来源指纹冻结后被修改。报告保留每份来源清单哈希和逐帧 `source_manifest_sha256`。正例与重复图片/篡改路线故障见 `output/capture_merge_demo_v1/report.json`。

合并后先按日期/路线检查数据覆盖，再以整个采集组生成最终 `group_splits.json`，之后才能预标注；这样 test 从第一次模型推理开始就是密封的。若单批采集使用 `--split-policy group-hash`，相邻帧仍保持在同一集合。`--condition-map` 可按绝对路径、文件名、stem 或最终 `capture_group` 为每段视频写入独立工况，未命中时才使用全局 `--conditions`；不能把多个视频工况的并集套在每一帧上。清单记录原视频和每张图片 SHA-256、原始帧号、时间戳、亮度、Laplacian 清晰度、质量标记、逐帧工况和数据集指纹。

不应手工逐图随机划分。合并清单仍为 `unassigned` 时，可先生成一个只读取冻结来源元数据的
确定性分组建议：

```powershell
& $python -m tools.plan_vehicle_capture_splits `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --output output\target_capture_001\split_proposal_report.json `
  --group-splits-output output\target_capture_001\suggested_group_splits.json
```

规划器以整个原视频 `capture_group` 为不可拆分原子，不读取图像像素或标注；优先为 test
满足 1000 帧、10 组、3 班次、3 路线和四类困难工况的独立覆盖，再从剩余组选择至少
3 个 validation 组并保留至少 3 个 train 组。它拒绝旧 `/1` 指纹、重复图片哈希、同一
原视频被伪装成多个组、组内来源漂移和已有嵌入 split。覆盖不足时报告仍会写出“把全部
组都当 test”的最大可达支持量，但命令返回非零、`group_splits=null`，且绝不创建
`suggested_group_splits.json`。覆盖充足时输出也只是待人工复核建议；审核 session、路线、
工况和保留集后才能复制/签名为最终 `group_splits.json`，不能把
`proposal_ready_for_human_review` 当成数据冻结或模型资格。

在启动预标注和昂贵的人工审核前，先运行只读元数据覆盖预检；该命令要求当前
`sanitation-target-capture-fingerprint/2`，重新计算指纹，检查外部分组恰好覆盖所有
`capture_group`，并验证组内 session/route/camera/source-video 来源不变：

```powershell
& $python -m tools.audit_vehicle_capture_metadata_coverage `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --output output\target_capture_001\metadata_coverage_report.json
```

预检只回答 test 是否已达到 1000 帧、10 个视频组、3 个班次、3 条路线，以及逆光、
湿地、叶堆、阴影各 50 帧且来自至少 3 个组；报告会逐项给出最少缺口。它不读取图像、
模型或标注，所以空帧数、各类实例、动态实例、距离分桶以及每工况的垃圾/障碍/空帧数量
仍须在签核和密封 test 验收中检查。即使本预检通过，也始终保持
`target_vehicle_qualified=false`、`motion_authorized=false`，不能当成模型或整车验收。
旧 `/1` 指纹演示清单会被失败关闭，不允许为了出报告而降级校验。

在线地图必须使用相机**采集**单调时间戳，不能使用推理完成时刻：默认垃圾需在 1 s 内命中两次才进入目标队列，相隔更久的单帧误检不能跨任务周期累计；不同帧中可用 0.30 m cell-to-footprint 半径关联由相机投影、定位和车身振动造成的小幅落点漂移，但同一时间戳的重复框仍只算一次；确认后目标保留到 MCU 清扫 ACK。采集回放若发生时间戳倒退会被拒绝。目标车 validation 应同时统计“单次误检被时间窗清除率”“真实垃圾在窗口内确认率”、确认延迟、同一实例跨帧落点距离分布及近邻不同垃圾误合并率，再冻结时间窗和关联半径；禁止在 test 上调参。

静态障碍的单帧证据立即进入安全 costmap；超过确认窗后还需连续三张可靠新帧的地面视场覆盖该 cell 且均未检出，才可把它作为未确认误检撤销。当前帧重新检出会先复位 miss；时间过去但相机已经转向、重复同一时间戳或位姿/道路平面失效时不得计 miss。目标车 validation 需分别统计真实静态障碍两帧确认率、确认延迟、单帧假阳性三次可见复核清除率、同帧重复框率、连续漏检概率、错误撤销率和视场 mask 覆盖误差；并用独立雷达/人工真值验证任何被撤销 cell 当时确实为空。

## 2. 三模型预标注

```powershell
python tools/preannotate_vehicle_frames.py `
  --manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --output data\target_capture_001_prelabels `
  --litter-model models\s100p\sanitation_litter_yolo11n.pt `
  --leaf-model models\s100p\sanitation_leaf_coverage_yolo11n_seg.pt `
  --obstacle-model models\s100p\sanitation_obstacle_yolo11n_seg.pt `
  --litter-threshold 0.01 --leaf-threshold 0.01 --obstacle-threshold 0.01
```

命令会生成两个必须隔离处理的标注包：

- `prelabels_coco.json` 只含 train/val，可导入开发用 CVAT/COCO 任务；所有模型标注均带
  `unreviewed_model_suggestion`，不是 ground truth。
- `blind_test_annotation_coco.json` 只含 test 图像、零 annotation，且明确记录
  `model_inference_run=false`、`model_output_embedded=false`。它必须导入另一个独立、受权限控制的
  人工标注任务，禁止复制 train/val 预标注、模型预测、主动学习结果或阈值信息进去。

工具在启动任何模型前逐图检查两个分区的文件路径、存在性和 SHA-256；只要一张图逃出采集根目录、
丢失或被修改就失败关闭。0.01 是保存 validation 阈值扫描候选的离线推理下限，不是部署阈值。
`review_queue.csv` 优先排列阈值附近结果、搜索漏掉但分割发现的 leaf、垃圾/障碍冲突、动态安全目标、
密集场景和劣质画面。没有检测结果的 train/val 帧作为难负样本候选保留；test 不会进入队列。
提供 `--group-splits` 后，工具要求每个采集组都有唯一分配并跳过所有 test；后续阈值选择器还会
再次拒绝任何含 test 图片的预测文件。

如果标注管理员需要先在 S100P 上建立盲测任务，而开发预标注模型尚未就绪，可运行纯标准库入口；
它不会导入模型运行时，也不会加载任何模型，只核对冻结 test 图像并生成同一种空 annotation 包：

```bash
python3 -m tools.prepare_blind_test_annotation \
  --capture-manifest /opt/cleaner-data/target_capture_001/dataset_manifest.json \
  --group-splits /opt/cleaner-data/target_capture_001/group_splits.json \
  --output /opt/cleaner-data/target_capture_001/blind_test_annotation_coco.json
```

S100P 非生产候选 `vision_022` 还提供直接调用现有 HBM 的 train/val 离线预标注入口。模型配置
逐项锁定 HBM 路径、SHA-256、输出类别顺序、保留类别、四类映射、离线候选底阈、NMS、分割
协议和 letterbox 填充值；任一 HBM 哈希变化都会在第一张图推理前失败。所有图片（包括 test）
会先校验路径与 SHA-256，随后只有 train/val 路径可以传入 HBM 后端：

```bash
cd /opt/cleaner-vision/releases/20260909_vision_022
python3 -m tools.preannotate_vehicle_hbm \
  --capture-manifest /opt/cleaner-data/target_capture_001/dataset_manifest.json \
  --group-splits /opt/cleaner-data/target_capture_001/group_splits.json \
  --model-config config/target_vehicle_hbm_preannotation_models_v1.json \
  --output /opt/cleaner-data/target_capture_001/hbm_prelabels
```

输出目录是一次性事务发布，包含 `prelabels_coco.json`、零标注的
`blind_test_annotation_coco.json`、`inference_records.jsonl`、`review_queue.csv` 和
`summary.json`。发布后立即用独立验收器复算文件哈希、图像分区、每图模型角色和模型哈希：

```bash
python3 -m tools.verify_vehicle_hbm_preannotations \
  --capture-manifest /opt/cleaner-data/target_capture_001/dataset_manifest.json \
  --group-splits /opt/cleaner-data/target_capture_001/group_splits.json \
  --model-config config/target_vehicle_hbm_preannotation_models_v1.json \
  --preannotation-output /opt/cleaner-data/target_capture_001/hbm_prelabels \
  --report /opt/cleaner-data/target_capture_001/hbm_prelabels_verification.json
```

当前配置运行垃圾搜索、ROADWork 静/动态障碍分割和 COCO 人/车/动物动态候选三个公开数据
候选 HBM，只用于缩短人工审核时间，均未通过目标车资格。特别是当前没有 leaf 专用 HBM：
审核人必须在每张 train/val 图中主动搜索单叶与叶堆并绘制 polygon，不能把“没有 leaf 模型建议”
当作空帧；test 继续完全盲标。2026-09-10 的三张公共图片板端烟测验证了 2 张开发图各执行
3 个 HBM 任务、1 张 test 的模型任务数为零；该烟测不是目标相机精度证据。

板端当前墙钟仍停留在 2025-08-27，`NTPSynchronized=no` 且 RTC 为 1970。模型输入使用图片
哈希、采集顺序与单调时间，不因该问题改变推理结果；但修复并验证系统时间前，板端生成的
`created_utc/verified_utc` 只能解释为“未同步系统墙钟读数”，不得作为目标车采集日期、跨设备
日志对齐或人工签核时间证据。

审核队列还会把 bbox 经与检测器相同的等比例 letterbox 换算到模型输入像素：短边 ≤6 px
记为 `tiny_target_le_6_model_input_px`，≤12 px 记为
`small_target_le_12_model_input_px`。它衡量模型实际看到的目标大小，而不是直接用原图像素，
因此可用于优先查找远距小垃圾/小障碍漏标，但不是准确率指标。对于同一 capture group，若
某标签在前后帧出现、中间帧消失，且两侧时间间隔分别不超过
`--temporal-neighbor-gap-s`（默认 2 s），中间帧记为
`temporal_one_frame_dropout:<class>`。该规则只是人工审核启发式，不宣称三帧属于同一实体；
test 帧在此逻辑执行前已经跳过，函数本身再次拒绝收到 test。由于低推理底阈可能令许多帧
的主 priority 同为 100，CSV 新增 `risk_score`，以“主 priority 降序、risk_score 降序、
采集组和时间”排序，让安全冲突、时间掉帧和 tiny 目标真正优先，而不改变旧 priority 字段。

公共 11 帧连续序列回归保持原有 222 条模型建议不变，识别出 8 帧 tiny、2 帧 small 和
3 帧单帧标签消失；最高两帧风险分均为 180，并确实排到队首。报告位于
`output/vehicle_preannotation_active_review_v3/`，机器可读摘要为
`vision/evidence/active_review_queue_real_sequence_2026-09-08.json`。这是公共软件诊断，
不是目标车真值或模型通过证据。

## 3. 审核与冻结规则

- 人工逐项修正 polygon、类别和漏标，审核人及时间写入标注版本记录。
- train/val 可进入主动学习；test 一旦冻结，只允许用于最终报告，不回流训练、选模或选阈值。
- 每轮模型保存数据集指纹、权重 SHA-256、阈值和错误切片；没有这些信息的分数不可作为验收证据。
- 至少单列空路面、单叶/叶堆、湿地反光、阴影、逆光、小目标、动态遮挡和垃圾/障碍相似物。

开发任务与盲测任务分别完成人工审核并导出 COCO 后，先合并两个**已人工复核**的包。合并器要求
development 图像集合恰好等于 train+val、blind-test 图像集合恰好等于 test，并拒绝 test annotation
中的 `score`、`source_model` 或未审核模型建议状态；它按冻结采集清单恢复文件名、尺寸、SHA、时间戳、
采集组和 split，不能通过导出文件偷偷换图或跨分区：

```powershell
python tools/merge_reviewed_vehicle_coco.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --reviewed-development-coco data\target_capture_001_reviewed\development_reviewed.json `
  --reviewed-blind-test-coco data\target_capture_001_reviewed\blind_test_reviewed.json `
  --output data\target_capture_001_reviewed\instances.json
```

合并结果仍明确为 `ground_truth=false`；字段门禁只能证明 test 包中没有显式模型痕迹，不能替代组织上的
盲标隔离和人工质量审核。下一步必须针对这个**精确的合并 COCO**生成逐帧签核模板：

```powershell
python tools/create_review_signoff.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --reviewed-coco data\target_capture_001_reviewed\instances.json `
  --output data\target_capture_001_reviewed\review_signoff.json
```

审核人必须在实际打开原图、核对所有 polygon 并主动搜索漏标后，把每帧的 `status` 改为 `approved`，填写非空 `reviewer` 和带时区的 `reviewed_utc`。模板记录该帧的 `annotation_count` 与 `annotations_sha256`；签核后只要修改实例数量、类别、polygon、bbox 或 `distance_m`，签核就会失效，必须重新生成并重新审核。零标注帧还必须显式设置 `empty_confirmed=true`，防止把漏标垃圾错误当作空路面难负样本。不要在标注完成前预先批量批准模板。

签核完成后使用严格发布器生成训练集：

```powershell
python tools/finalize_vehicle_dataset.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --reviewed-coco data\target_capture_001_reviewed\instances.json `
  --review-signoff data\target_capture_001_reviewed\review_signoff.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --output data\target_vehicle_yolo_frozen_v1
```

发布器要求四类完整 taxonomy、每帧具名且带时区的 `approved` 签核、签核与最终 COCO 哈希完全一致、空帧明确复核、图片 SHA-256 未变化、每个采集组有唯一 split，并拒绝相同图片哈希跨 split。每个 polygon 必须是有限数值、位于图像边界内、至少三个不同顶点、面积不小于 1 px²、没有连续重复点和自相交；越界坐标不再静默裁剪。输出 `/2` 版 `dataset_lock.json` 保存审核策略、COCO 内容指纹、所有输入及发布文件哈希；旧 `/1` 数据锁没有“签核绑定最终标注”和“空帧确认”证据，不能进入当前阈值冻结与正式验收。`frozen_test.json` 单独列出永远不得回流训练/选模/阈值选择的 test 组；`ground_truth_val.json` 与 `ground_truth_test.json` 将两套真值物理分离并分别写入数据锁。阈值阶段只能打开前者，权重和阈值冻结后最终验收才允许打开后者。

仓库内的正例/故障注入报告为 `output/annotation_integrity_demo_v4/report.json`，实际冻结产物在同目录的 `frozen_dataset/`。它验证合法示例可以发布、bbox/area 会由审核 polygon 重新派生且预标注 score/source 字段不会进入真值，而“签核后改类别”“polygon 越界”“polygon 自交”和“空帧未确认”都会失败关闭；该 fixture 只证明发布门禁，不证明目标车标注本身正确。

## 4. 用最终 HBM 只在 validation 上冻结四类阈值

为了让 0–3/3–6/6–10 m、落叶 mask 和四类指标可审计，人工真值中的 `litter/leaf` 标注必须额外记录实测或同步估计的 `distance_m`。建议预标注阶段把模型推理下限降至 0.01，保留足够候选供 validation 扫描；这些输出仍只是模型预测，不是人工真值。

模型完成训练、量化和 OpenExplore 编译后，先在 **S100P 板端**用最终三个 `.hbm` 对 validation 全量推理。这个工具只读取采集清单、分组和图片，不读取 validation 真值，也不会触碰 test 帧：

```powershell
python tools/predict_vehicle_validation.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --runtime-backend s100p-hbm `
  --leaf-model-protocol semantic-logits `
  --litter-model models\target\litter_search.hbm `
  --leaf-model models\target\leaf_coverage.hbm `
  --obstacle-model models\target\obstacle_semantic.hbm `
  --litter-floor 0.01 --leaf-floor 0.01 --obstacle-floor 0.01 `
  --output output\target_vehicle_v1\validation_predictions_hbm.json
```

输出的 `model_provenance` 同时记录每个 HBM 的 SHA-256、`runtime_backend=s100p-hbm`、模型协议、推理底阈、格式、最大输出数，以及 graph 输入/输出名称、shape、dtype 和实际解码顺序组成的运行时契约及其 SHA-256。推理底阈必须小于或等于后续扫描的 `--minimum-threshold`；否则低分候选已经不可逆地丢失，阈值选择器会拒绝继续。使用 `semantic-logits` 时，每张 validation 图还会产生哈希锁定的压缩 `uint16/65535` leaf 概率旁路；这是像素阈值重算的输入，不能删除或改写。不可用训练机 `.pt` 的 validation 预测替代量化 HBM 预测，因为量化和编译可能改变分数分布、排序与 mask。

```powershell
python tools/select_vehicle_thresholds.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --dataset-lock data\target_vehicle_yolo_frozen_v1\dataset_lock.json `
  --ground-truth data\target_vehicle_yolo_frozen_v1\ground_truth_val.json `
  --predictions output\target_vehicle_v1\validation_predictions_hbm.json `
  --output output\target_vehicle_v1\frozen_thresholds.json `
  --minimum-threshold 0.01 --maximum-threshold 0.95 --step 0.01 `
  --minimum-recall 0.90
```

工具对 `litter` 使用 box IoU≥0.5；YOLO `leaf/static_obstacle/dynamic_obstacle` 使用实例 mask IoU≥0.5；`semantic-logits` leaf 则直接把人工 leaf polygon 合成逐图 union，与稠密概率逐像素扫描 P/R/IoU/F1。每类在满足 validation Recall≥0.90 的候选中选 F1 最高点；如果没有任何阈值满足约束，会明确写入 `constraint_met=false`。预测 COCO 一旦包含 test 图片、缺少三个模型角色/哈希/后端/模型协议/推理底阈/HBM运行时契约、概率旁路缺失或哈希改变、契约哈希被修改，或任一推理底阈高于扫描下限，工具立即拒绝。输出文件不可覆盖，且记录采集清单、分组、人工真值、预测文件、最终模型身份和 validation 帧数。

### 4.1 用最终表面 HBM 冻结阈值并密封 test

可通行面使用独立的像素真值和证据文件，不能把上面的四类 COCO 阈值或公共 GOOSE 的 0.75 直接套用。审核人先在原始分辨率逐图确认 validation 二值 mask（0=不可通行，255=可通行），再生成哈希清单：

```powershell
python tools/build_surface_annotations.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --mask-dir data\target_surface_v1\val_masks `
  --split val --reviewer "审核人姓名" `
  --reviewed-utc "2026-09-07T10:00:00+08:00" `
  --output data\target_surface_v1\val_annotations.json

python tools/predict_surface_validation.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --model models\target\traversable_surface.hbm `
  --output output\target_surface_v1\validation_predictions

python tools/select_surface_threshold.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --annotations data\target_surface_v1\val_annotations.json `
  --predictions output\target_surface_v1\validation_predictions\report.json `
  --minimum-threshold 0.05 --maximum-threshold 0.95 --step 0.01 `
  --minimum-traversable-iou 0.50 `
  --minimum-nontraversable-recall 0.95 `
  --output output\target_surface_v1\validation_evidence.json
```

第一条命令要求 mask 目录恰好等于 val 帧集合，拒绝混入 test、缺图、错尺寸、非二值像素、重复 image id 和未分配采集组，并绑定 capture/split/原图/mask SHA。第二条命令只对 val 图运行最终 S100P HBM，完全不读取真值，保存 `uint16/65535` 稠密概率与 graph runtime contract。第三条命令验证所有哈希后只在 val 扫描阈值；必须同时达到 traversable IoU≥0.50 和 nontraversable recall≥0.95 才写出 `qualified=true`。冻结阈值是 validation 决策，runtime contract 本身与阈值无关，两者在证据中分别锁定。

test mask 应保存在独立、受控目录。权重和阈值冻结后，先运行不接触真值的 test 推理，再由独立评测进程打开 test mask 一次：

```powershell
python tools/build_surface_annotations.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --mask-dir data\target_surface_v1\test_masks `
  --split test --reviewer "独立测试审核人" `
  --reviewed-utc "2026-09-07T10:30:00+08:00" `
  --output data\target_surface_v1\test_annotations.json

python tools/predict_surface_test.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --validation-evidence output\target_surface_v1\validation_evidence.json `
  --model models\target\traversable_surface.hbm `
  --output output\target_surface_v1\frozen_test_predictions

python tools/evaluate_surface_test.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --group-splits data\target_capture_001_reviewed\group_splits.json `
  --validation-evidence output\target_surface_v1\validation_evidence.json `
  --test-annotations data\target_surface_v1\test_annotations.json `
  --test-predictions output\target_surface_v1\frozen_test_predictions\report.json `
  --output output\target_surface_v1\frozen_test_evaluation.json
```

test 推理器要求 validation 证据已经合格，并逐项比较 HBM 文件 SHA、绝对路径、后端、完整 runtime contract、数据集指纹及 capture/split 哈希；它只输出 test 概率，不接受任何 test 真值参数。评测器随后固定使用 validation 阈值，不再扫描；它验证 test 清单、原图、mask、概率 sidecar、模型和 validation 证据哈希，报告两项 test 指标与是否满足相同门槛。任何 sidecar 或源文件变化都会失败，输出也拒绝覆盖。该软件链已由模拟 HBM 测试覆盖，但在取得真实目标车 mask 和最终 `.hbm` 前不会产生合格的实车结果。

## 5. 密封 test 推理与实车感知验收

阈值冻结后，测试推理器只读取模型、采集清单、`frozen_test.json` 和阈值，不读取人工 test 真值：

```powershell
python tools/predict_frozen_vehicle_test.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --frozen-test data\target_vehicle_yolo_frozen_v1\frozen_test.json `
  --thresholds output\target_vehicle_v1\frozen_thresholds.json `
  --runtime-backend s100p-hbm `
  --leaf-model-protocol semantic-logits `
  --litter-model models\target\litter_search.hbm `
  --leaf-model models\target\leaf_coverage.hbm `
  --obstacle-model models\target\obstacle_semantic.hbm `
  --output output\target_vehicle_v1\frozen_test_predictions.json
```

它会核对 test 帧顺序、图片 SHA-256、数据集指纹、`selection_split=val`、四类 validation 召回约束、模型 SHA-256、模型协议、运行后端与 HBM graph 张量契约，并拒绝覆盖旧预测。任何 `constraint_met=false`、协议不符或输出布局已变化的模型都不能打开 test。离线精度测试为测量模型上限，会在每张冻结帧上运行三模型；真实级联的计算开销仍由板端 A–E 日志测量。

然后运行严格实车验收：

```powershell
python tools/evaluate_vehicle_acceptance.py `
  --capture-manifest data\target_capture_001\dataset_manifest.json `
  --ground-truth data\target_vehicle_yolo_frozen_v1\ground_truth_test.json `
  --predictions output\target_vehicle_v1\frozen_test_predictions.json `
  --frozen-test data\target_vehicle_yolo_frozen_v1\frozen_test.json `
  --dataset-lock data\target_vehicle_yolo_frozen_v1\dataset_lock.json `
  --thresholds output\target_vehicle_v1\frozen_thresholds.json `
  --output output\target_vehicle_v1\perception_acceptance.json
```

正式 `acceptance` 还会再次核对预测中保存的阈值文件 SHA-256、四个数值、validation/test 模型角色哈希、后端和运行时契约内容/哈希；正式证据要求 `s100p-hbm`，因此不能用 `.pt` 预测或手工改写 COCO 冒充量化板端结果。输出文件不可覆盖，并保存三个冻结 HBM 的完整 provenance；后续目标车 `sequence` 必须通过 `--perception-acceptance` 引用这份合格报告。默认严格门槛包括：

- test 至少 1000 帧，其中至少 100 帧无垃圾；
- test 至少来自 10 个独立原视频采集组、3 个独立日期/班次和 3 条路线，且来源字段必须由 `/2` 采集指纹覆盖；
- litter、leaf、静态障碍、动态障碍各至少 100 个实例（动态障碍旧兼容门槛也保持至少 100 个）；
- 四类中的每一类至少分布在 3 个独立采集组，不能把 100 个高度相关实例全部截自同一视频；
- `litter+leaf` micro Precision/Recall/F1 均 ≥0.95；
- litter、leaf、静态障碍、动态障碍各自 Recall ≥0.90；
- leaf 实例 mask Precision/Recall/F1 均 ≥0.95，匹配条件 mask IoU≥0.5；
- 静动态障碍合并图像空间像素 IoU ≥0.50；
- 垃圾总误报及空路面误报均 ≤50/1000 帧；
- 所有垃圾真值具有 `distance_m`；0–3、3–6、6–10 m 每段至少 50 个实例、来自至少 3 个采集组且 Recall≥0.90，>10 m 继续报告但默认不作为当前工作距离门禁；
- `backlight/wet/leaf_pile/shadow` 每个工况至少 50 帧、3 个采集组、20 个垃圾实例、10 个障碍实例和 10 张确认无垃圾帧；每个切片垃圾 Precision/Recall≥0.90、障碍 Recall≥0.90、合并障碍像素 IoU≥0.50、空路面垃圾误报≤50/1000 帧；
- 人工真值及采集清单哈希必须与 `dataset_lock.json` 一致；预测帧集合必须与密封 test 完全一致。

这些是正式 `acceptance` 默认值，不能为了让已有小样通过而降低。开发夹具可以通过 CLI 的 `--minimum-*` 参数缩小门槛，但报告会完整记录实际采用的全部样本量和性能要求。当前分层故障注入见 `output/stratified_acceptance_demo_v3/report.json`：支持充分的完美 fixture 通过；少一张 shadow 帧、完全没有 6–10 m 真值、总体误报门禁通过但困难工况空帧出现集中误报，以及所有帧虽取得 F1=1.0 却都来自同一视频/日期/路线，都会分别失败。

障碍像素指标验证摄像头语义占据，不能替代投影后地图几何、整车定位和碰撞安全验收；后者继续使用独立真值栅格、全站仪/AprilTag/RTK 和实物障碍重复试验。

同步保存人工/雷达标注的局部真值栅格、视觉流水线预测栅格、真值有效覆盖 mask 和安全关键区 mask 后，先建立配对清单。`valid_mask` 中 1 表示独立真值传感器在该时刻确实观测且完成审核的 cell，0 表示未知区域；未知区域既不能当自由空间，也不能计入 TP/FP/FN。`critical_mask` 标出车辆在该路线/作业窗可能扫掠的行驶走廊、路口、窄道和目标接近区，必须由独立路线/场地真值生成并完全落在 `valid_mask` 内，不能从待验预测障碍图反推。

```json
{
  "schema": "sanitation-map-evaluation-manifest/1",
  "pairs": [
    {
      "pair_id": "route01-frame000100",
      "truth_grid": "truth/frame_000100.npz",
      "prediction_grid": "prediction/frame_000100.npz",
      "valid_mask": "valid/frame_000100.npy",
      "critical_mask": "critical/frame_000100.npy",
      "truth_timestamp_s": 1234.500,
      "prediction_timestamp_s": 1234.520,
      "capture_group": "20260903-route01-video01",
      "capture_session": "2026-09-03-am",
      "capture_route": "dongguan-route01",
      "truth_frame_id": "local-map",
      "prediction_frame_id": "local-map",
      "truth_source": "survey_lidar_manual"
    }
  ]
}
```

正式目标车地图验收必须使用该清单：

```powershell
python tools/evaluate_map_accuracy.py `
  --pair-manifest data\target_map_truth\pair_manifest.json `
  --evidence-scope target_vehicle `
  --output output\target_vehicle_v1\map_acceptance.json
```

工具要求每对栅格的分辨率、范围、原点和坐标系完全一致，真值/预测时间差≤50 ms，每对都有唯一 ID、独立真值来源、有效 mask 和关键区 mask；单对有效覆盖≥20%，关键区占有效真值区≥10%。默认正式证据至少 100 对、10 个视频组、3 个班次、3 条路线，其中至少 30 对含障碍、10 对含动态障碍、30 对含垃圾，至少 30 对的关键区含障碍且累计至少 50 个八连通障碍组件。它在有效 mask 内累计静态、动态、合并障碍及垃圾层的 cell P/R/IoU/F1，并用八邻域距离场报告双向 P95 落点误差；关键区另要求障碍像素 Recall≥0.98，且每个真值连通组件在 0.20 m 内至少有预测命中，组件 Recall≥0.95。后一项专门防止大面积墙体让总体 Recall/距离 P95 看起来合格，却漏掉行驶走廊中的小锥桶、路桩或儿童。总体门槛仍为静态 IoU≥0.70、动态 IoU≥0.60、合并障碍 Recall≥0.90、垃圾 IoU≥0.50、障碍双向 P95≤0.20 m。目标车障碍真值/预测二值阈值固定为 0.62，垃圾真值/预测阈值固定为 0.40；CLI 既不允许改动这些口径，也不允许降低正式门槛。每个 pair 的 truth/prediction/valid/critical 四件套必须唯一，原样复用只计一次并被目标档拒绝。输出不可覆盖且带内容 ID；安全包络加载时会复核 pair manifest 与所有文件 SHA，重新读取 100 对源栅格/mask、重算每项指标和检查，故手改数字后重新生成内容 ID 也无效。真值与预测文件 SHA-256 完全相同时同样失败；`truth_source` 若声明为待验视觉预测或同一流水线也会失败。

旧的 `--truth-grid/--prediction-grid` 直接配对方式仅保留给 `development/synthetic` 烟测；当 `--evidence-scope target_vehicle` 时必须提供 pair manifest。`output/map_evidence_demo_v2/report.json` 是 6 对 fixture：有效区外故意加入的预测占据不会被错记为 FP，而 200 ms 时间差、坐标系名不一致、缺 valid/critical mask、以及全部地图对来自同一序列，即使 IoU=1.0 也会失败；另一个故障总体障碍 Recall 仍合格，但漏掉关键区单 cell 障碍组件，因组件召回门禁失败。它只验证证据契约，不是目标车地图精度。

## 6. 相机内参、完整外参与独立地面验证

先用棋盘格完成相机内参和畸变标定，在线帧必须使用同一分辨率和同一去畸变参数；本工具的地面点输入默认已经去畸变。随后在平坦路面以车体后轴中心/规划原点为坐标原点，`x` 向前、`y` 向左，布置至少 12 个可精确测量的标志点：其中至少 8 个用于拟合、至少 4 个锁定为独立验证。点应覆盖近/中/远距离、左右两侧和足够大的图像宽高范围，不能全部排成一条线，也不能把同一观测同时放进拟合和验证。

```json
{
  "evidence_scope": "target_vehicle",
  "camera_intrinsics": {
    "width": 1280, "height": 720,
    "fx": 820.0, "fy": 815.0, "cx": 640.0, "cy": 360.0,
    "camera_height_m": 1.0, "pitch_down_deg": 20.0,
    "max_ground_range_m": 20.0
  },
  "calibration_points": [
    {"point_id":"cal-01", "pixel_uv":[1012.3,491.5], "vehicle_xy_m":[2.0,-0.8]}
  ],
  "validation_points": [
    {"point_id":"val-01", "pixel_uv":[818.0,394.0], "vehicle_xy_m":[2.5,-0.3]}
  ]
}
```

```powershell
python tools/calibrate_camera_ground.py `
  --input data\target_calibration\ground_control_points.json `
  --output output\target_calibration\calibration_report.json `
  --camera-output configs\camera_target_vehicle.json
```

默认要求拟合点 ≥8、独立验证点 ≥4、控制点二维非共线、前向跨度 ≥2 m、横向跨度 ≥1 m、图像宽/高覆盖均 ≥10%，相机高度在 0.2–3.0 m。拟合先用 3 px 阈值的固定种子 RANSAC 排除坏点击，再以内点精修；内点必须 ≥8 且占全部拟合点 ≥75%，空间/图像覆盖也按内点重算，所有离群 `point_id` 在报告中明示。独立验证像素 P95 ≤3 px、地面 RMSE ≤0.10 m、地面 P95 ≤0.20 m。任何门槛失败时报告返回码为 2，且不会写 `camera-output`。报告和相机配置都是不可覆盖的版本化产物；合格相机 JSON 的 `_calibration` 记录输入哈希、报告哈希和报告路径，避免装错外参版本。输出包含完整 `rotation_camera_to_vehicle` 与 `translation_camera_to_vehicle_m`；`camera_height_m/pitch_down_deg` 仍保留为人读摘要和旧配置兼容，但投影优先使用完整外参。只做标定可安装 `pip install -e ".[calibration]"`；训练依赖也会提供 OpenCV。

如果去畸变后的图像仍看到车罩、仪表台、雨刷、固定支架或清扫机构，必须在输入的 `camera_intrinsics` 中加入像素多边形 `excluded_image_polygons`。每个 polygon 至少三点、不得越界/退化/自交；标定器会把它原样锁入最终相机 JSON。运行时先从垃圾和障碍实例的最低接地带删除这些像素，接地带完全位于排除区的误检不会写图；被排除区投影到地面的范围也不作为自由视场，因此不会用仪表台区域“看不见障碍”去清除旧静态占据。示例见 `configs/camera_full_extrinsics_example.json`。坐标必须由本车固定相机图像逐像素复核，公开 RoLID 演示配置不得复制到目标车。

真实跨域故障证据来自 RoLID 最坏连续漏检段的四帧：GOOSE 障碍模型在 0.20 阈值产生 9 个实例，其中 7 个 `dynamic_obstacle` 全部落在手工自车遮挡 polygon 内，两个 `static_obstacle` 接地点均保留；可视化确认被删除的主要是挡风玻璃下缘/仪表台误分，而其中一次保留的静态实例覆盖左侧护栏。报告为 `output/evaluation/rolid11k_obstacle_cross_domain_v1/self_occlusion_filter_report.json`。这只证明固定掩膜能阻止确定的自车区域污染地图；同一模型仍会漏掉其他帧护栏，不能替代目标车护栏/路缘数据、雷达、超声或独立急停。

合成烟测在真实值 `(前移0.25, 左移0.08, 高1.10)m`、偏航 4° 的相机上加入固定 0.5 px 点选噪声；恢复平移约 `(0.249,0.078,1.102)m`，独立验证像素 P95 约 0.51 px、地面 RMSE 约 0.013 m、P95 约 0.024 m。当前包含证据范围、RANSAC 内点审计与哈希的不可覆盖发布产物为 `output/camera_calibration_demo/report_v4.json` 与 `camera_calibrated_v4.json`。它明确标记 `evidence_scope=synthetic`，只验证标定数学和门禁，不是目标车标定证据。实车还应在装配、碰撞、维修或相机支架移动后重标，并在振动/坡面数据上用地图真值继续验收。

### 6.1 生成规划、监视和验收共用的空间安全包络

完成相机标定和独立地图验收后，还必须用全站仪、RTK 或 AprilTag 参考位置、实际路径跟踪记录以及重复抢占停车试验测量定位误差、横向跟踪误差、视觉/主机反应、制动时间和停车距离。原始 JSONL 用 `tools/analyze_motion_safety_trials.py` 生成定位、跟踪、动态响应三份不可覆盖报告，再以 `tools/build_spatial_safety_envelope.py` 合并相机、地图及上述报告。详细字段、默认门槛与公式见 `docs/PLANNING_AND_MCU.md`。

规划和序列命令传同一 `--safety-envelope configs\spatial_safety_target_v1.json`；运行时 `tools/assess_plan_runtime.py` 与独立路线验收 `tools/evaluate_plan_safety.py` 也传同一文件。计划 JSON 会内嵌生成时包络；若当前要求提高、计划仍带旧小包络，在线监视会进入 `preempt_stop_replan`，而不是继续执行。`configs/spatial_safety_envelope_example.json` 和 `output/spatial_safety_demo_v2/` 都是合成/格式示例，不能作为真车安全距离。

## 7. 相机帧与里程计/SLAM 时间同步

地图回放既支持旧版每帧内嵌 `pose`，也支持推荐的独立位姿流。生产采集应保存原始单调时钟，不要预先把“最近 pose”复制进每一帧：

```json
{
  "traversable_surface_evidence": {
    "path": "surface/traversable_surface_evidence.json",
    "sha256": "<64-hex SHA-256>"
  },
  "pose_samples": [
    {"timestamp_s": 1.00, "x_m": 0.00, "y_m": 0.00, "yaw_deg": 179.0},
    {"timestamp_s": 1.10, "x_m": 0.12, "y_m": 0.00, "yaw_deg": -179.0}
  ],
  "ground_plane_samples": [
    {"timestamp_s": 1.00, "normal_vehicle_xyz": [0.1045, 0.0, 0.9945], "offset_m": 0.0, "confidence": 0.94, "source": "lidar_plane"},
    {"timestamp_s": 1.10, "normal_vehicle_xyz": [0.1736, 0.0, 0.9848], "offset_m": 0.0, "confidence": 0.96, "source": "lidar_plane"}
  ],
  "frames": [
    {
      "timestamp_s": 1.05,
      "image": "frames/000001.jpg",
      "traversable_mask": "surface/000001.png",
      "traversable_mask_sha256": "<64-hex SHA-256>"
    }
  ]
}
```

在正式节能验收尚未生成时，不能直接进入 `target_vehicle`，否则会形成“没跑路线就没有验收、没有验收就不能跑路线”的循环。实车采集阶段使用专用 `supervised_trial` 档；它仍要求目标车相机、冻结感知 test、表面 test、四个最终 HBM、S100P+千问 A–E、道路平面、动态预测、空间安全包络、运动档案和 BMS 能耗标定全部合格，只暂时不要求正在采集的配对路线节能结论。每次运行必须使用唯一 ID 和新的空输出目录：

```powershell
python -m sanitation_vision.cli sequence `
  --manifest data\energy_trials\pair-01-candidate\sequence.json `
  --camera output\target_camera\camera_calibrated.json `
  --runtime-backend s100p-hbm `
  --model models\target\litter_search.hbm `
  --leaf-model models\target\leaf_coverage.hbm `
  --obstacle-model models\target\obstacle_semantic.hbm `
  --surface-model models\target\traversable_surface.hbm `
  --surface-model-backend s100p-hbm `
  --surface-threshold 0.75 `
  --thresholds output\target_vehicle_v1\frozen_thresholds.json `
  --perception-acceptance output\target_vehicle_v1\perception_acceptance.json `
  --board-acceptance output\board_run\acceptance.json `
  --energy-calibration output\vehicle_energy\calibration_report.json `
  --evidence-scope supervised_trial `
  --supervised-trial-id pair-01-candidate `
  --output output\energy_trials\pair-01-candidate `
  --require-ground-plane --predict-dynamic-obstacles `
  --safety-envelope output\target_vehicle_v1\qualified_safety_envelope.json `
  --motion-profile-limits output\target_vehicle_v1\motion_profile.json `
  --mcu-output output\energy_trials\pair-01-candidate\mcu_plan.bin
```

该档只有 `supervised_trial_motion_authorized=true` 时才允许导出 MCU；`target_vehicle_motion_authorized` 和 `production_energy_claim_authorized` 始终为 false。`run_report.json` 以 `run_content_id` 绑定完整内容，并保存当次 `planner_identity`、计划与 MCU SHA。车辆执行后还必须生成执行收据：

```powershell
python tools/build_trial_execution_receipt.py `
  --sequence-run-report output\energy_trials\pair-01-candidate\run_report.json `
  --trial-id pair-01-candidate `
  --ack-log output\energy_trials\pair-01-candidate\completed_acks.bin `
  --odometry output\energy_trials\pair-01-candidate\odometry.json `
  --bms-log output\energy_trials\pair-01-candidate\bms.json `
  --output output\energy_trials\pair-01-candidate\execution_receipt.json
```

`odometry.json` 和 `bms.json` 都必须声明相同非空 `clock_id`，且采样使用同一个单调时钟。默认要求里程计至少 10 点、最大间隔 ≤0.20 s，BMS 最大间隔 ≤1.0 s；BMS 时间必须覆盖完整里程计执行区间。收据逐帧解码 MCU ACK，要求所有硬件动作按序 completed、清扫位匹配、所有 checkpoint 得到授权且最后 STOP 已 ACK；实际里程相对命令误差不超过 `max(0.20 m, 5%)`，起终点和 P95 横向误差不得超过目标车 `control_tracking_error + localization_error` 预算。加载时会从计划、ACK、里程计和 BMS 原文件重新计算，手改 `qualified=true` 无效。

同一次运行还要用固定审计机位拍摄清扫前/后图像，由独立复核者分别完成只含 `litter`/`leaf` 的单图 COCO polygon 标注，并生成清扫效果收据：

```powershell
python tools/build_cleaning_outcome.py `
  --before-image data\energy_trials\pair-01-candidate\before.png `
  --before-coco data\energy_trials\pair-01-candidate\before.coco.json `
  --after-image data\energy_trials\pair-01-candidate\after.png `
  --after-coco data\energy_trials\pair-01-candidate\after.coco.json `
  --metadata data\energy_trials\pair-01-candidate\cleaning_audit_metadata.json `
  --output output\energy_trials\pair-01-candidate\cleaning_outcome.json
```

元数据模板见 `configs/cleaning_audit_metadata_template.json`。每个 pair 必须给出共享的 `layout_id`，baseline/candidate 两份前置审计都必须与之相同且使用同一个 `camera_pose_id`；`trial_operator_name` 与 `reviewer_name` 忽略大小写和首尾空格后必须不同。前后图必须尺寸一致、内容哈希不同、`after_captured_at` 晚于 `before_captured_at`，复核时间不得早于 after 图，并明确声明固定场景期间没有新垃圾进入。每个 COCO annotation 还必须带 `attributes.material`，取值限于 `leaf/paper/plastic/cigarette_butt/metal/glass/organic/textile/mixed_other`，防止用 `plastic_1/plastic_2` 伪造材质多样性；`leaf` 类必须对应 `material=leaf`。离散垃圾按实例数计算，落叶按 polygon 并集像素计算；若两类同时存在，最终覆盖率取两者回收率的较小值，同时每种材质自身也必须达到 ≥95%，不能让某一类完全漏扫后被总体均值掩盖。正式门禁要求前置离散垃圾至少 10 件或落叶至少 10,000 px，完整路线试验覆盖至少 3 种材质和 2 种 `surface_condition`；越界、退化、重复顶点或自交 polygon 均拒绝。收据绑定五份源文件 SHA 并在加载时重新栅格化计算，因此 pair JSON 中手填的 `litter_coverage` 不参与正式统计。姓名分离、固定机位与“无新垃圾”仍属于人工审计事实，必须保留现场记录；软件能发现字段不一致，但不能自行证明真实身份或现场纪律。

配对输入的 baseline/candidate 每侧必须提供 `supervised_trial_id`、`sequence_run_report.path/sha256`、`execution_receipt.path/sha256` 和 `cleaning_outcome.path/sha256`；分析器会验证报告、计划、下行 MCU、完整上行 ACK、实际轨迹、BMS、清扫前后源图/标注、板端验收和能耗标定，并拒绝任何一次运行、执行收据或清扫效果收据复用。正式耗时取执行收据的同钟轨迹区间，路径长度取实际里程计累计距离，覆盖率取清扫效果收据；输入 JSON 内同名摘要字段不会被信任。完成至少 10 个 pair 后生成 `--route-energy-acceptance`，才执行下面的正式命令：

```powershell
python -m sanitation_vision.cli sequence `
  --manifest data\target_route\synchronized_sequence.json `
  --camera output\target_camera\camera_calibrated.json `
  --runtime-backend s100p-hbm `
  --model models\target\litter_search.hbm `
  --leaf-model models\target\leaf_coverage.hbm `
  --obstacle-model models\target\obstacle_semantic.hbm `
  --thresholds output\target_vehicle_v1\frozen_thresholds.json `
  --perception-acceptance output\target_vehicle_v1\perception_acceptance.json `
  --board-acceptance output\board_run\acceptance.json `
  --energy-calibration output\vehicle_energy\calibration_report.json `
  --route-energy-acceptance output\vehicle_energy\paired_route_report.json `
  --evidence-scope target_vehicle `
  --output output\target_route_map `
  --max-pose-interpolation-gap 0.20 `
  --max-pose-extrapolation 0.05 `
  --require-ground-plane `
  --max-ground-plane-interpolation-gap 0.20 `
  --max-ground-plane-extrapolation 0.05 `
  --min-ground-plane-confidence 0.80 `
  --predict-dynamic-obstacles `
  --dynamic-prediction-horizon 2.0 `
  --safety-envelope output\target_vehicle_v1\qualified_safety_envelope.json `
  --motion-profile-limits output\target_vehicle_v1\motion_profile.json `
  --mcu-output output\target_route_map\mcu_plan.bin
```

没有内嵌 `detections` 或 `detections_file` 时，`sequence` 直接对每张 `image` 运行 SEARCH→近场 leaf→障碍三模型级联。默认 backend 是训练机 Ultralytics；S100P 使用 `--runtime-backend s100p-hbm`，经官方 `hbm_runtime.HB_HBMRuntime` 送入 Y/UV 双平面 NV12，并复用仓库六/十输出解码器。输出不依赖 runtime 声明顺序，而会按 stride 与通道 shape 唯一匹配；实际输入/输出契约进入模型 provenance。每帧检测快照写入 `detections/`，并在 `sequence_results.json` 记录原图 SHA-256、快照 SHA-256、类别计数和推理时间；图像尺寸必须与相机标定完全一致。`run_report.json` 绑定输入清单、相机、三模型、冻结阈值、感知 test 验收、能耗标定、配对路线节能验收、地图、路线和 MCU 二进制哈希。冻结阈值文件也绑定用于 validation 推理的三个模型 SHA-256、运行后端与契约哈希；正式 HBM validation 必须用最终 `.hbm` 生成预测并冻结阈值。`target_vehicle` 除检查 validation 阈值外，还会拒绝缺失/失败/烟测档的感知 test 报告、任何被放宽的正式门槛、缺少距离或困难工况检查、少于 1000 帧/100 空路面帧/10 采集组/3 班次/3 路线的证据，以及 acceptance、阈值和当前三个 HBM 间的哈希/后端/协议/运行契约差异。不能拿 `.pt` 结果、validation-only 结果或手工改写 `passed=true` 冒充量化板端验收。

目标车规划不再使用代码中的占位能耗。`--energy-calibration` 必须是 `sanitation-energy-calibration/2`：至少 8 条标定、4 条独立验证，并绑定逐试验原始 BMS 日志；加载时重算积分、非负拟合、设计秩/条件数和验证 MAPE/R²。`--route-energy-acceptance` 必须是 `sanitation-paired-route-trials/2`：至少 10 个顺序平衡 pair、3 个 session、3 条路线、5 个采集组、3 种清扫材质和 2 种路面工况；每次运行绑定唯一 BMS/安全日志、执行收据、独立清扫效果收据及同一部署清单，候选运行绑定同一能耗标定；平均节能和 10,000 次 bootstrap 95% 下界都须 ≥5%，总体及逐材质实测回收率 ≥95%，且平均实测耗时不增加。它还必须与本次 `--board-acceptance` 文件 SHA 完全一致，并通过 `sanitation-planner-identity/1` 匹配当前 `planning.py` SHA 和完整 `PlannerConfig`；算法或任一规划参数变化都会使旧报告失效。两份证据均合格后，四项实测系数才注入 `PlannerConfig`；缺一项时拒绝目标车 MCU 导出。完整字段见[清扫路径规划、能耗模型与 MCU 接口](PLANNING_AND_MCU.md)。

表面输入有两种互斥方式。离线预计算时，每帧 `traversable_mask` 必须是与去畸变相机画面同尺寸、仅含 0/255 的无损灰度/1-bit PNG，并在清单提供 SHA-256；在线方式则用上述最终 HBM 逐帧生成同规格 PNG并把实际 SHA 写入运行报告。语义模型方式必须把 4.1 节 `evaluate_surface_test.py` 产生的 `sanitation-traversable-surface-test-evaluation/1` 合格输出作为 `traversable_surface_evidence`；只完成 `sanitation-traversable-surface-evidence/1` validation 阈值冻结会被明确拒绝，不能授权目标车。正式 test 默认至少 1000 帧、10 个独立采集组，并通过 `traversable_iou`/`nontraversable_recall`；在线模型还须逐项匹配最终 HBM SHA、完整 `sanitation-s100p-hbm-runtime-contract/1` 及其规范化 SHA和单独冻结的 validation 阈值。模板在 `configs/traversable_surface_evidence_template.json`，默认 `qualified=false`，只用于说明最终 test 输出字段，不能手工改成通过。雷达表面方式仍可使用独立的 `lidar_surface_validation` 证据。运行时 leaf polygon 以可见实例面积统计，普通垃圾框以底部三点/下包络统计，默认支持率 ≥0.80 才写入可清扫层；失败记录在 `surface_rejected`，同帧人员、车辆和设施障碍仍继续建图。

冻结的 `litter/leaf` 类工作点还会与 `litter_confirmation_hits` 联合派生地图清扫证据门槛。例如 litter=0.11、leaf=0.03、要求两帧确认时，累计地图门槛为 `min(0.11,0.03)×2=0.06`；每帧仍分别按类别门槛筛选，因此 0.04 leaf 可以进入地图，而 0.04 litter 会被拒绝。这样不会再出现“检测入口接受低阈值落叶，但规划器固定 0.40 永远不清扫”的断链。正式值只能来自目标车 validation 冻结文件。

### MCU 执行回执、清扫提交与下一轮规划

`sequence` 产出的 `grid.npz`、`plan.json` 和 `mcu_plan.bin` 只是“地图快照、完整计划和下行命令”，不能在发出命令时就删除垃圾。下行每个硬件动作都要求 MCU 在物理动作完成后返回一个 24 字节 `sanitation-mcu-ack/1` 帧；主机按接收顺序原样追加为 `completed_acks.bin`。固件不得在刚收到 drive 时提前回 ACK，清扫 drive 的 ACK 还必须带 `cleaning=1`。完整字节布局、CRC 和抢停帧见 `docs/PLANNING_AND_MCU.md`。

到达某个目标后，可把“从计划第一条硬件命令开始、至少包含该目标最后一条清扫 drive 完成 ACK”的有序前缀提交到新地图：

```powershell
python -m sanitation_vision.cli clean-commit `
  --grid output\target_route_map\grid.npz `
  --plan output\target_route_map\plan.json `
  --ack-log output\target_route_map\completed_acks.bin `
  --evidence-scope target_vehicle `
  --output output\target_route_map\grid_after_clean_0001.npz
```

生产模式禁止用 `--target-id` 人工声称清扫完成。提交器逐帧校验 ACK magic、CRC、plan tag、command id、动作、清扫位和严格顺序；计划采用 `sanitation-plan-identity/2`，其 `plan_id` 绑定地图 `lineage_id/revision`、目标坐标、waypoint、清扫半径、安全包络及全部命令，修改 JSON 后沿用旧 ACK 会失败。输出同时生成 `grid_after_clean_0001.npz.commit.json`，记录计划、输入地图、ACK 流和输出地图 SHA-256。

地图为每个垃圾 cell 保存最近证据 revision，也持久化已经消费的 commit id。因而一次 ACK 只清除计划快照中已经存在、且位于冻结清扫半径内的证据；规划以后重新观察到的残留或新垃圾不会被旧 ACK 抹掉，必须进入下一轮识别和规划。同一 ACK 对后继地图重放也会被拒绝。下一轮必须以 `grid_after_clean_0001.npz` 为输入，并使用 ACK 时刻的最新同步位姿重新规划，不能继续发送旧计划剩余帧；若执行过程中地图安全性变化，则先完成抢占 STOP/ACK 门禁再规划。

每个结果记录 `pose_sync.valid/method/bracket_gap_s/extrapolation_s/error`。位置线性插值，yaw 使用最短弧；超过 200 ms 的里程计包围间隔、超过 50 ms 的外推、时间戳非单调、线速度 >3 m/s 或角速度 >180°/s 的跳变均拒绝该相机帧写图。没有 pose 的旧版清单也会失败，不能静默假定 `(0,0,0)`。被拒帧仍推进动态障碍的真实时间衰减，但其垃圾/障碍检测不进入地图；若输出标注图，未投影检测显示为灰色 `unmapped`。不仅“所有帧都无同步位姿”会失败：只要最新相机帧缺可靠 pose 或道路平面，也禁止借用较早位姿生成计划。目标车模式还要求目标车相机标定、逐帧道路平面、三套本地可哈希模型、validation 冻结阈值、合格安全包络和合格运动参数；任一项缺失时不授权目标车 MCU 输出。

### 7.1 每帧局部道路平面

固定相机外参只描述“相机相对车身”，不能描述车辆当前所在道路相对车身的局部平面。清单可像上例一样提供独立 `ground_plane_samples`，也可在单帧中内嵌 `ground_plane`。平面使用车体系 `n·p + offset_m = 0`，法向必须为朝车顶的单位向量，`source` 和 `confidence` 必填；结果记录在 `ground_plane_sync`。默认生产门禁为插值包围间隔 ≤200 ms、外推 ≤50 ms、相邻法向变化 ≤90°/s、坡度 ≤20°、绝对高度偏移 ≤0.30 m、置信度 ≥0.80。超限帧保留检测/标注记录但不写地图，且不能成为规划起始帧。

推荐来源按优先级为：车前近地 3D 激光、多线雷达或深度点云鲁棒平面拟合；双目/深度相机近地平面；带轮胎接地点/悬架行程约束的车身模型；IMU 与高程地图、点云或悬架信息的融合结果。**原始 IMU 的绝对姿态不能单独作为道路平面**：车辆沿稳定斜坡行驶时车体和重力都倾斜，但道路在车体系中仍可能接近 `z=0`；反之单侧台阶/路拱可能改变局部路面却几乎不改变车身姿态。实现会拒绝 `source=imu/raw_imu/absolute_imu_attitude`，融合估计必须使用能说明道路相对车身几何的明确来源名。

若板端已有车体系点云，可用 `estimate_ground_plane()` 在线运行，或先用离线入口核对数据：

```powershell
python tools/fit_ground_plane_points.py `
  --input data\target_route\ground_points_000001.npz `
  --output output\target_route\ground_plane_000001_v1.json `
  --evidence-scope target_vehicle
```

NPZ 必须含形状为 `N×3` 的 `points_vehicle_xyz`，并包含 `timestamp_s` 或由命令行覆盖；JSON 也可使用同名字段。默认在前向 0.3–10 m、横向 ±3 m、垂向 ±5 m 的 ROI 内做 128 次 RANSAC，再以 PCA 两轮精修。发布门槛为 ROI 点数 ≥80、内点 ≥60、内点率 ≥65%、RMSE ≤3.5 cm、P95 ≤6 cm、前向/横向覆盖 ≥2/1 m、相对车体坡度 ≤20°、偏移 ≤0.30 m、综合置信度 ≥0.80。报告保存输入 SHA-256、全部门槛和失败候选；不合格时 `ground_plane_sample=null` 并返回非零退出码，不能只因残差好看就绕过覆盖/支持门禁。

未传 `--require-ground-plane` 时保留 `calibrated_flat` 兼容模式，便于旧数据和桌面烟测；车载启动脚本必须启用严格开关。可先运行 `tools/create_ground_plane_demo.py` 检查投影/同步接口，再运行 `tools/create_ground_plane_estimation_demo.py` 检查点云估计与退化拒绝。前者的 8° 下坡合成场景里，错误固定平地假设在 2–8 m 产生 3.689 m P95、4.044 m 最大落点偏差；后者从含 18% 障碍离群点的点云把法向恢复到 0.0065°。两者均为 `evidence_scope=synthetic`，不验证目标车传感器。

### 7.2 动态障碍地图跟踪与短时预测

开启 `--predict-dynamic-obstacles` 后，动态检测的三个接地点先投影到地图坐标，取中心作为跨帧观测。若检测器/ByteTrack 已给出非负 `track_id`，地图跟踪器优先使用该 ID；否则按类别和恒速预测位置做贪心最近邻关联。默认两次命中后发布轨迹，超时 1 s 删除，最大物理速度 5 m/s，速度以 0.60 系数更新；2 s 预测每 0.25 s 一个点，基础不确定半径 0.25 m 并以 0.20 m/s 扩大，置信度半衰期 3 s。

预测走廊只向独立临时层加入占据概率，不能沿相机射线写自由空间；每个新帧用当前全部活动轨迹替换上一帧预测层，真实动态观测层则继续按物理时间衰减。这样同一轨迹不会在 15 FPS 下反复累加成长期“幽灵墙”。同一帧的重叠预测圆只取最大证据，避免多个时间点重复叠加成虚假高置信。无检测帧会从最后状态外推到当前时刻并衰减，超过轨迹超时后停止发布。相同帧重复外部 ID、非单调时间戳、非有限坐标和同一 ID 暗示的超速跳变均拒绝。`sequence_results.json` 的每帧 `dynamic_tracking` 保存速度、观测龄、预测点、半径和置信度，便于在目标车上逐轨迹复核。

### 7.3 底盘减速与清扫有效速度标定

路线上的“速度设为 0.45 m/s”不是瞬时物理状态。目标车应在相同载荷、电量区间、轮胎和地面条件下做至少 10 次从巡航速度到谨慎速度的阶跃，使用统一单调时钟测出指令发出至车速开始下降的延迟，以及稳定减速段实际达到的减速度。每次写一条：

```json
{"type":"speed_step","trial_id":"step-001","initial_speed_mps":1.20,"target_speed_mps":0.45,"command_latency_s":0.16,"achieved_deceleration_mps2":0.78}
```

清扫上限必须用回收效果确定，而不是用路线经过即算完成。对每个候选速度档至少运行 6 次、摆放总数不少于 100 件，覆盖至少 3 种材质和 2 种干湿/铺装工况的完整笛卡尔组合；每种材质、每种路面和每个“材质×路面”组合的摆放量分别不得少于 20、20、10 件。人工清点输入与回收数量：

```json
{"type":"cleaning_trial","trial_id":"clean-045-01","speed_setting_id":"v045","speed_mps":0.45,"presented_items":25,"collected_items":24,"material":"leaf","surface_condition":"wet_asphalt"}
```

同一 JSONL 输入执行：

```powershell
python tools/calibrate_motion_profile.py `
  --input data\vehicle_motion\speed_and_cleaning_trials.jsonl `
  --output output\vehicle_motion\motion_profile_v2.json `
  --evidence-scope target_vehicle
```

工具以延迟 P95 和减速度 P05 生成保守预瞄，并只从总体、每种材质、每种路面以及每个“材质×路面”组合均达到回收率 ≥95% 的速度档中选择最高值。`material` 和 `surface_condition` 使用受控词表，不能用编号别名虚增多样性。`sanitation-motion-profile-calibration/2` 输出不可覆盖，包含内容 ID，并绑定原始 JSONL 的路径和 SHA-256；生产规划加载时会重新读取原始行、复算全部分层结果并核对报告，因此仅修改 `planner_limits` 或重新计算内容 ID仍会失败。synthetic/development 数据永远不能生成 `qualified=true`。直接填写 `--cautious-deceleration/--speed-command-latency/--cleaning-speed` 只能配合 `--allow-unqualified-motion-profile` 做软件烟测。

## 8. S100P/千问 A–E 日志分析

不能先跑任意模型再给报告补一个“千问并发”标签。四类感知和表面密封 test 都通过后，先在板上为本次部署生成不可覆盖清单：

```powershell
python tools/build_s100p_deployment_manifest.py `
  --thresholds output\target_vehicle_v1\frozen_thresholds.json `
  --perception-acceptance output\target_vehicle_v1\perception_acceptance.json `
  --surface-test-evaluation output\target_surface_v1\frozen_test_evaluation.json `
  --qwen-model models\qwen\qwen-small-int4.gguf `
  --qwen-name "实际模型完整名称" `
  --qwen-quantization "实际量化格式" `
  --qwen-context-length 4096 `
  --qwen-runtime "实际运行时及版本" `
  --board-serial "实际S100P序列号" `
  --rdk-os-version "实际版本" `
  --openexplore-version "实际版本" `
  --hbm-runtime-version "实际版本" `
  --output output\board_run\deployment_manifest.json
```

生成器核对四类感知 test、表面 test、阈值文件和四个最终 HBM 的 SHA/runtime contract，直接哈希实际千问模型文件，并锁定板卡与运行时版本。修改任一 HBM、千问文件、上下文长度、量化格式或运行时后必须生成新清单并完整重跑 A–E。清单中的 `manifest_id` 是规范化内容哈希；不能手填。

板端流水线以 JSONL 写事件：

```json
{"deployment_manifest_sha256":"<deployment_manifest.json的SHA-256>","mode":"C","type":"vision","timestamp_s":1.25,"end_to_end_ms":54.2,"dropped":false,"frame_age_ms":54.2,"obstacle_age_ms":68.0,"pose_age_ms":42.0,"ground_plane_age_ms":42.0,"dynamic_tracking_ms":2.4,"dynamic_track_count":1,"dynamic_prediction_cells":132,"queue_depth":1,"scheduler_mode":"nominal","motion_authorized":true,"published":true}
{"deployment_manifest_sha256":"<同一SHA-256>","mode":"C","type":"system","timestamp_s":1.25,"power_w":24.1,"temperature_c":67.0,"vision_memory_mb":380,"cpu_utilization_pct":42,"bpu_utilization_pct":63,"ddr_bandwidth_mb_s":8100,"throttled":false}
{"deployment_manifest_sha256":"<同一SHA-256>","mode":"C","type":"llm","timestamp_s":1.25,"tps":23.8,"ttft_ms":132}
```

完整验收直接执行；严格档默认要求 A–E 五种模式全部出现：

```powershell
python tools/analyze_board_acceptance.py `
  --events output\board_run\events.jsonl `
  --deployment-manifest output\board_run\deployment_manifest.json `
  --output output\board_run\acceptance.json `
  --require-ground-plane-evidence `
  --max-ground-plane-age-ms 150 `
  --require-dynamic-prediction-evidence `
  --max-dynamic-tracking-p99-ms 10 `
  --mode A --mode B --mode C --mode D --mode E
```

默认门槛为视觉 P99 ≤100 ms、有效 FPS ≥15、丢帧率 ≤5%、温度 ≤85°C、视觉常驻内存 ≤1024 MB。每条事件都必须带与命令中部署清单文件 SHA 完全相同的 `deployment_manifest_sha256`。每条 vision 事件必须包含帧龄、障碍证据龄、相机时刻位姿对齐龄、最新帧队列深度、调度模式、运动授权和是否发布；正式 acceptance 强制启用道路平面与动态预测证据，不能再用兼容开关省略。动态跟踪 P99 默认 ≤10 ms。严格档要求队列深度 ≤1、已发布帧 P99 龄 ≤200 ms、运动授权时障碍证据 P99 龄 ≤250 ms、位姿和平面时刻对齐 P99 龄均 ≤150 ms，旧帧不得发布，旧相机/障碍/位姿/平面证据必须阻止运动。普通模式至少 60 s/300 帧，D 模式至少 7200 s；D 还要求 `mapping_enabled+recording_enabled`、逐条 `throttled` 遥测以及视觉内存增长 ≤50 MB/h。C/D 相对 A 的 P99 退化不得超过 25 ms。目标车最终报告为 `sanitation-s100p-acceptance/7`，绑定部署清单与事件日志 SHA；旧 `/4–/6` 或 smoke 报告只作开发诊断。

B 模式的 `llm` 事件应写入 `state="idle"`、非负有限的 `resident_memory_mb` 和首次响应 `ttft_ms`；C/D 应写入正数 `tps` 与非负有限 `ttft_ms`，仅有字段名、TPS=0、NaN 或负值不会通过。A 模式 CPU/BPU 利用率必须在 0–100%，DDR 带宽必须非负有限。D 模式另写：

```json
{"mode":"D","type":"pipeline","timestamp_s":0,"mapping_enabled":true,"recording_enabled":true}
```

E 模式必须分别注入相机断流、模型异常和队列拥塞，并记录安全状态和响应时间：

```json
{"mode":"E","type":"fault","timestamp_s":10.0,"fault_kind":"camera_disconnect","safe_state":"stopped","reaction_ms":210}
```

允许的 `fault_kind` 为 `camera_disconnect/model_error/queue_overflow`，默认安全响应上限 1000 ms。缺帧、缺模式或缺遥测都会失败，而不是静默通过。能耗使用功率时间序列梯形积分。

仓库的 0.2 s 演示日志只能用烟测档验证解析器；其 `passed=true` 明确不等于完整矩阵合格：

```powershell
python tools/analyze_board_acceptance.py `
  --events data\board_acceptance_demo\events.jsonl `
  --output output\board_acceptance_demo\smoke.json `
  --profile smoke --mode C
```

该报告只证明性能/功耗证据是否完整并达到门槛；识别精度、地图误差和碰撞安全仍必须使用同步实车真值另行验收。
