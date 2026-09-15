# 数据集与达到 95% 指标的路线

## 类别定义

首版以“清扫策略相关”而不是材料学细分类：

| 类别 | 典型对象 | 动作 |
|---|---|---|
| leaf | 单片/堆积/湿落叶 | 降速、提高刷盘覆盖，堆积过厚时绕行或二次清扫 |
| plastic | 瓶、袋、膜、杯 | 正常清扫；大塑料袋防缠绕 |
| paper | 纸张、纸盒、纸杯 | 正常清扫；湿纸团增加停留 |
| metal_glass | 罐、金属、玻璃 | 降速；大/尖锐物触发风险策略 |
| organic | 果皮、食物残渣 | 正常清扫，湿滑风险加权 |
| bulky_other | 大件、烟蒂、绳线、电池、未知垃圾 | 按尺寸/未知风险分级，必要时人工确认 |

障碍类别另建：person、bicycle、motorcycle、car、truck、animal、curb、bollard、barrier、tree、pole、wall、cone、bin。水面/积水建议做可行驶属性分割，不归入垃圾。

## 数据构成建议

公开预训练：TACO + pLitter + 合法授权的路面/落叶数据。实车主数据建议至少：

- 12,000-20,000 张经时间去重的关键帧；
- 其中 30%-40% 为“无目标/难负样本”；
- 每个核心垃圾类至少 1,500 个实例，leaf 建议同时标单片和 pile 区域；
- 4 个时段、晴/阴/雨后、沥青/水泥/砖/草边、逆光/阴影；
- 摄像头安装位姿与量产一致，不能只用手持近景。

高相关难负样本：黄褐色路面斑、树影、井盖、标线、碎石、花坛、排水口、反光水渍、塑料质感广告图、地面贴纸。误报帧必须保留空标签回灌。

## 数据切分

- 单位是 `route_session = 日期 + 路线 + 摄像头 + 连续视频段`，不是单张图片。
- 70% train、15% val、15% test；测试集至少含一个完全未见路线和一种未见天气组合。
- 相邻帧、同一垃圾实例的不同角度不得跨 split。
- 冻结 test 的哈希清单；主动学习只从未标注池加入 train，禁止看 test 选模型。

每个日期/路线先用 `prepare_vehicle_video.py` 独立抽帧，再用 `merge_vehicle_captures.py` 合并；合并器复制并复核图片哈希，拒绝重复内容、重复原视频和被改动的 session/route/camera 来源。正式 test 至少覆盖 10 个视频采集组、3 个日期/班次和 3 条路线；每类、每个 0–3/3–6/6–10 m 距离段及每个困难工况还须来自至少 3 个采集组。帧数不能代替独立采集组数量。

`plan_vehicle_capture_splits.py` 可在清单仍为 `unassigned` 时给出元数据独立的确定性
train/val/test 建议。它以完整原视频组为原子，先满足 test 的结构覆盖，再保留至少 3 个
validation 和 3 个 train 组；不读取像素和标注，避免按目标分布挑 test。重复图片、同一
视频跨组、已有 split 和来源篡改均失败关闭。若当前采集不足，即使把所有组放进 test
仍达不到门槛，CLI 会返回非零且不生成分组文件。生成成功也只是待人工核对的建议，不能
直接宣称 test 已冻结。

合并并按组分配 train/val/test 后，先用
`python -m tools.audit_vehicle_capture_metadata_coverage` 做标注前元数据预检。它只接受当前
`/2` 数据指纹，复算不可变来源并核对 test 帧/组/session/route 以及
`backlight/wet/leaf_pile/shadow` 的帧数和独立组数，缺多少会直接写入 `shortfalls`。
这是提前发现采集设计缺口的结构门禁，不检查图片语义或标注内容；各类实例、空帧、动态
障碍、距离分桶和工况内真值数量仍由冻结数据发布器与密封 test 验收器负责。

仓库 `tools/prepare_taco.py` 对 TACO 按 batch 哈希分组切分，避免随机逐图切分造成相似图泄漏。

RoLID-11K 使用官方 train/validation/testing JSON，但仓库转换器还会做第二层完整性审计：检查缺图、重复文件名、跨 split 重叠和完全重复框。当前公开归档中有 1 帧同时出现在 validation 与 testing，严格转换保留 validation、从 testing 排除；另有 2 个 validation 重复框会被去重。任何这类修正必须留在 `conversion_report.json`，不可静默修改。

图像级 P/R 还不足以评价连续摄像头。`evaluate_temporal_detection.py` 必须读取已冻结的 validation 阈值报告并核对模型路径/可用 SHA，逐帧一对一匹配后报告正例帧命中、连续漏检、场景级两次命中可达性和空帧误报；图片和标签实际字节共同生成 split 指纹，逐帧预测另存哈希绑定 JSONL。若数据没有 object track ID，任何“两次命中”只能称为场景级，不得冒充同一物体跟踪。若 split 没有空帧，空场误报率必须为 `null`；当前 RoLID test 的 2,373 帧全部为正例，不能用它验证误报率。

目标车每帧还要完整标注可通行清扫面，至少区分道路/人行清扫面与绿化带、护栏外、台阶、沟渠、车体遮挡和封闭区。表面模型的冻结 validation/test 必须按视频组隔离，同时报告 traversable IoU 和更安全关键的 nontraversable recall；不能只看大面积道路 pixel accuracy。运行清单逐帧绑定二值 mask SHA-256，检测到的 leaf polygon 以面积、普通垃圾以最低接触带计算表面支持率；未达到冻结门槛的目标只能留作检测/人工提示，不能进入清扫目标地图。人工公共图 polygon 可验证软件闸门，但不得填写成目标车模型资格。

pLitterStreet 官方 Zenodo API 明确给出 CC BY 4.0 与 open access；8,764,662 字节标注包的 MD5 已与官方值一致。10 类版含 13,064 图、79,101 个框和 196 张空图，但没有实例 polygon；4 类版含 15,138 图、88,060 个 polygon 实例，类别为 Plastic、Pile、Face mask 和 Trash bin。官方逐帧 split 虽然文件名无重叠，10 类版 train/val、train/test、val/test 仍分别共享 138、134、125 个采集组；4 类版则共享 151、157、135 个采集组，均不能直接用作独立性能证据。

`tools/prepare_plitterstreet_grouped_coco.py` 已将 4 类版合并后按保守相机序列分组，并在来源域内确定性分层。V4 保留全部 15,138 张图，将 302 个采集序列原子分为 226/46/30 组（11,606/2,330/1,202 图），train/val/test 采集组交叉均为 0；除只有一个序列的 Mekong_2020 只能进入 train 外，其余七个来源域均覆盖三段。清理器从 polygon 重建 88,007 个实例的 bbox/area，拒绝 35 个缺失或退化 polygon 和 18 个重复几何，并裁回 6,195 个越界标量坐标。独立审计确认三个 split 均无非法框、越界框或重复框，检测与实例分割结构有效。审计中 139/35/14 个 `bbox_area_mismatch` 表示非矩形 polygon 的面积小于其外接框面积，是 COCO 正常语义，不计为无效标注。

这仍不等于可直接训练“自动清扫决策”：13.7 GB 图片尚未整包落盘并做内容哈希，当前只用 HTTP Range 抽取了跨 split/类别的 12 张原图做 CRC 和全分辨率覆层审核；样本包含草地、河岸和土坡，Pile 还可能是大件或燃烧垃圾。Plastic/Face mask 只能先作为候选垃圾并叠加可通行表面门控，Pile 必须做尺寸/危险人工复核，Trash bin 必须映射为静态障碍。相关机器可读证据位于 `configs/ontology/plitterstreet_alignment.json`、`data/plitterstreet_grouped_annotations_v4/report.json` 和 `output/dataset_semantic_audit/plitterstreet_grouped_v4_split_audit.json`，语义资格在目标表面、清扫容量和全图哈希补齐前保持 `pending`。

为了测量现有轻量模型的真实跨域差距，又从 V4 的每个 validation/test 采集组各取一张文件名哈希确定的帧，选择过程不读取类别或实例数量。所得 46+30 张图分别含 145/80 个 Plastic、Face mask 或 Pile 候选实例，另有 6/7 个 Trash bin 只保留为障碍语义；两段采集组交叉为 0，76 个原图 SHA-256 全唯一且远程 ZIP CRC 全通过。它没有参与训练。五个现有 checkpoint 都只在 validation 选阈值，再一次性打开 test；各项均未接近 P/R/F1 0.95。由于 test 结果已经被观察，这 30 张从现在起只能做公开诊断，不能用于后续模型选择或调参；下一轮必须另留未打开的采集组/目标车 test。

为获得可实际运行但不越过语义边界的候选模型，`extract_plitterstreet_candidate_detection_subset.py` 对 V4 全部 302 个采集组各取一张标签无关的确定性哈希帧；train 的 226 张通过官方 ZIP Range 下载，val/test 的 46/30 张复用并逐图校验已有 SHA/CRC。安全运行类固定为 `candidate_plastic/candidate_pile/candidate_face_mask/bin`，分别有 train 789/21/79/20、val 124/7/14/6、test 62/6/12/7 个框。`audit_yolo_detection_dataset.py` 独立复核 302 个图像/标签配对、1,147 个归一化框、类别范围和跨 split 内容哈希；训练器还会把 dataset report 的 `training_role/prohibited_use` 写入总结，并拒绝把该报告配成 `litter/leaf` 直接清扫类。

960 输入消融严格复用上述 train/validation 身份，只从 640 的 validation-selected epoch46 继续训练 15 轮；没有读取 public test。选模比较仅限 `best.pt/last.pt` 的逐类 validation 指标，阈值也只在同一 validation 上按每类 Recall≥0.50 冻结。该实验可回答“更高输入分辨率是否值得送入板端 profile”，不能回答目标车泛化，更不能把已经打开的 30 组 public test 再包装成密封 test。机器可读报告将 `test_evaluated=false`、`target_vehicle_qualified=false`、`deployment_eligible=false` 固定在 `output/evaluation/plitterstreet_candidate_yolo11n_960_finetune15_v1/validation_only_ablation.json`。

该 30 组 test 已在早期跨域诊断中打开，因此即便后续只对冻结 epoch27 执行了一次结果计算，它仍只能称为“公开诊断”，不能重新包装为密封 test。新模型、阈值、增强或分辨率选择不得读取该 test；正式结论必须另采低机位目标车组并预先冻结。公开候选的每次预测在地图中还必须经不同时刻确认、5 秒 TTL，以及可通行表面/清扫容量/危险清除三个外部证据门，数据类别名本身永远不构成清扫授权。

StreetView-Waste 是另一个相机域很接近的候选：官方资料称其由垃圾收运车的两只 180° 鱼眼相机采集，分割任务含 7,230 张图、5,149 个实例 mask、4,197 张正例并包含负例。仓库 clone 只含 README、MIT LICENSE 和一张总览图；原始下载端点返回 401，项目又明确要求另签数据许可协议，所以仓库 MIT 许可不能推定覆盖数据。公开总览主要是垃圾桶旁溢出物，并未证明小型路面垃圾或落叶覆盖。该来源记录在 `configs/ontology/streetview_waste_overflow_alignment.json`，在拿到协议、原图/mask/split 并完成序列泄漏及可通行表面审核前同样保持 `pending`。

CigWasteNet 是烟头候选检测补充源，不是 leaf 源。固定 commit 的完整数据含 2,000 张 512×512 图和同数 OBB 标签；`audit_yolo_obb_dataset.py` 逐图验证四顶点归一化几何、退化/自交、图片解码、配对、精确 SHA、发布者源键和 dHash 近重复。原 1,508/392/100 split 未发现跨段重复，但逐文件统计显示 2,000 个标签全为 `cig_butt`、每图恰好一个，README 提到的 `non_cig_butt` 在标签中为零。覆层抽查还发现草地、泥地及宽于烟头实体的矩形 OBB 背景，因此 `prepare_cigwastenet_detection.py` 只将 OBB 外接框映射为 `litter_cigarette_butt_candidate`，发布报告强制 `semantic_training_eligible=false`，不能加入 leaf 分割、清扫授权或密封目标车 test。

该来源的 100 图 test 已用三个旧模型及其既定 validation 阈值打开一次，只可作为跨域诊断。后续模型、输入分辨率、增强和阈值不得以其结果选择；若要把烟头纳入量产 taxonomy，必须另采低机位目标车正例、同场空路面/树枝/叶梗难负样本和可通行表面标记，并预先冻结新的组级 test。

`tools/prepare_joint_yolo.py` 用于组合多个二值 YOLO 数据源。它会完整解码每张图、拒绝缺标签或非五列检测标签、检查源内 split 路径重叠，只对 train 按来源等量循环重采样，val/test 保持唯一。当前 TACO+RoLID 清单在排除 3 张截断 TACO JPEG 后为每域 7,990 条、合计 15,980 条训练记录；最终指标仍须分别在 TACO 和 RoLID 原始 test 上报告，禁止用混合平均分掩盖域退化。

GOOSE 官方数据为 CC BY-SA 4.0，机器人/非结构化道路 RGB 提供 64 类像素标签，含 `leaves`、`debris` 和多种障碍。虽然 `leaves` 位于 Vegetation 分组，官方 labeling policy 对 ID 5 的文字定义明确是道路/小径等平坦表面上的 fallen leaves，并规定底层表面已难辨认且面积至少 400 px² 时才标注。因此该类可用于**密集落叶覆盖块预训练和诊断**，但不能支撑稀疏单片落叶召回、完整覆盖标注、目标车精度或发布训练资格；GOOSE-Ex 复核还发现少量活体植被污染/歧义样本。完整 2D train/val 压缩包约 22.5/2.9 GB；官方 train/validation 目录还包含同名采集序列，任何源类实验仍须显式排除 validation 序列名。

已通过 HTTP Range 审计而非整包下载确认：GOOSE train 含 7,845 对 RGB/label-id、23 个序列，validation 含 962 对、8 个序列。对官方 PP-LiteSeg 教师的 16 张 source-`leaves` positive validation 小样（4 个序列）独立复核得到 Precision=0.687、Recall=0.155、IoU=0.144、F1=0.253；训练序列小样则曾得到 IoU=0.741，二者巨大落差说明不能用训练连续帧自证泛化。这些数字只描述 GOOSE 的 ≥400 px 落叶覆盖块任务，不是稀疏单片落叶或目标清扫车指标。

可通行面开发基线采用独立的动作语义归并：GOOSE ID 3/7/9/11/21/23/24/31（cobble、bikeway、pedestrian crossing、road marking、sidewalk、asphalt、gravel、soil）为 traversable，其余包括 undefined、vegetation、water、curb、snow 和物体全部保守为 nontraversable。转换器保留源图/label/mask 三组 SHA 并拒绝重复图和序列交叉；当前 250 张/15 序列训练与 32 张/8 序列验证间 SHA/序列零重合。该 grouping 是本项目的动作策略，不是 GOOSE 官方二分类任务；公开源域约束通过也不能填写到目标车 validation 证据，更不能生成目标车所需的 `sanitation-traversable-surface-test-evaluation/1`。

历史严格版先固定 validation 的 8 个序列名，再从 GOOSE train 候选中排除同名序列，得到 108 张训练帧（259 个 source-`leaves` 连通区、31 张空源类图）和原 16+16 validation 正负帧；每条记录保留归档成员路径、序列、源类像素数和许可证。nano 学生在该 validation 的最佳像素 IoU/F1 仅 0.113/0.204；它只验证数据/导出接口。后续 LR-ASPP 候选可作为覆盖块预训练种子，但二者均不能替代实车标注和冻结测试。

环卫 leaf 的机器可读本体位于 `configs/ontology/sanitation_leaf_v1.json`：只包含可通行清扫面上的脱落叶片，明确排除树、灌木、草、绿化带、阴影、标线和无叶土壤。外部数据源必须提供 `dataset-semantic-alignment/1` 审核文件，并按具体用途运行 `tools/audit_dataset_semantics.py`；本体哈希、许可证、HTTPS 类别证据、标注几何能力或具名带时区审核任一缺失都会失败。GOOSE 仅通过新设的 `fallen_leaf_patch_pretraining`，对 `leaf_coverage_segmentation` 和 `leaf_search_detection` 仍失败关闭；机器可读范围记录在 `configs/ontology/goose_leaves_alignment.json`。

若取得 Roboflow/YOLO 实例分割导出，先用 `tools/audit_leaf_yolo_dataset.py` 检查 `train/valid/test` 全部图片与标签、单类 polygon、图片可解码性和跨 split 相同内容，并生成每段均匀抽样的轮廓复核图。结构审计与语义资格是两个独立条件：`pending` 来源可以先做结构审计，但报告中的 `training_eligible` 必为 false；只有人工全分辨率复核 living-vegetation 排除、空路面难负样本、湿叶/阴影/标线和 mask 边界后，才能由具名审核者把 alignment 改为 `qualified`。59 张小集即便通过，也只能 warm-start，不能取代实车冻结测试。

论文中出现数据集名称或结果图不等于数据已经开放。RdIC/RdOC 虽把 `leaves` 明确列为道路垃圾像素类，但尚无原始图、mask、划分清单、标注规范和数据专用许可，登记在 `configs/ontology/rdic_rdoc_leaves_alignment.json` 为 `pending`。`Fallen_leaf218` 的公开 GitHub commit 也只有演示图和脚本；仓库 README 或外部表格中的下载声明不能代替逐文件哈希与许可证。二者在取得原始数据前均不得拼入训练集。

名称含 leaf、提供实例 mask 或已有 nano 权重也不等于目标语义匹配。Zenodo `DETECT LEAVES`（record 20090333）官方资料说明其训练数据来自葡萄、棉花等植物形态学集合，处理 leaf blade/vein、品种/物种和标本方向，并以 360° 旋转增强训练 YOLO 分割；这与“位于可通行清扫面上的脱落叶片”不是同一任务。记录审核时许可证字段为空，且没有扫路车视角、道路难负样本或可清扫表面标签。因此 `configs/ontology/detect_leaves_botanical_alignment.json` 固定为 `rejected`；即使下载 9.6 GB 归档也不能进入 leaf 训练或初始化，现有审计在 `--require-qualified` 下以非零状态失败。

ROADWork 仅用于候选障碍预训练。官方数据许可为 ODC-By 1.0，代码为 MIT；不要混入另有 BDD100K/Mapillary 许可的 `discovered_images.zip`。已下载的官方 annotations.zip 为 66,903,277 字节，SHA-256 `34d54b0a68648f901ac5f5e095b0e2fa82aa8177e80bb27b28c0f9b92efdde11`。GPS split 实际 COCO 标注为 17 类：Cone/Fence/Drum/Barricade/Barrier/Vertical Panel/Tubular Marker/Arrow Board/Work Equipment/两种临时交通控制牌共 11 类进入静态障碍；Police Officer/Police Vehicle/Work Vehicle/Worker 共 4 类进入动态能力障碍；Bike Lane 和 `Other Roadwork Objects` 忽略。训练/验证分别有 5,318/2,098 图、60,757/21,261 实例，映射后静态实例为 51,808/17,395，动态实例为 8,793/3,818。

官方 GPS split 不能被包装成独立目标车验证：有 GPS 的跨 split 样本实测最近 150.084 m、符合 100 m 声明，但训练集 2,338 张没有 GPS 元数据，完整声明无法独立复核；train/validation 仍共享 194 个视频和 222 个 sequence。候选转换因此默认采用官方 Pittsburgh-domain train/validation，其来源集合彼此隔离；`pghXX_*` 文件按 `pghXX` 序列原子分组，所有无法进一步证明独立性的 `IMG_*` 相机卷保守视为一个组。选择器固定 seed `20260907`，用加权 set-cover 覆盖 15 个映射源类和静/动态的小中大 bbox 层；先从每个来源组选择一张，再仅对 train 允许每组最多 8 帧，validation 始终每组 1 帧。当前清单为 train 256 图/46 组、validation 64 图/64 组，validation 覆盖 16 个城市。Range 抽取器用 4 个独立 HTTP 会话断点补齐 320 张真实 JPEG，完成后以单 worker 根据 ZIP64 中央目录全量复核尺寸、CRC32 与 SHA，并按原清单确定性排序报告。

`prepare_roadwork_obstacle_yolo.py` 对选择清单同时作用于两个 split，并把清单、选择报告与完整抽取报告 SHA 写入转换报告；它验证解码尺寸、逐图/逐标签 SHA、17 类契约、跨集图像 SHA 和来源组零重合。Pittsburgh-domain validation annotation id 37439 与 GPS validation id 17793 是已知零宽 Fence，只有这两条可被显式过滤，出现新的非法标注会失败；完全相同的映射 polygon 也按图像/角色/几何去重并保留源 annotation ID。当前候选 train 写出 3,402 个静态和 693 个动态 polygon，validation 写出 773/212 个；train/validation 分别移除 100/46 个重复 polygon。

64 图/985 实例 validation 上，旧 GOOSE 权重的总体 box/mask mAP50 为 0.02645/0.02435，静态 mask 仅 0.00126。通用 YOLO11n-seg 在 256 图上微调 30 轮后，只用 validation 按较弱类别 mask mAP50 选择 epoch21：总体 box/mask mAP50 为 0.285/0.242；静态为 0.342/0.317，动态为 0.229/0.168。可视化虽消除了大部分树木/路面灾难性误铺，但仍存在远距小目标漏检、静动态混淆和建筑误报。候选已导出 10 输出 S100P 布局浮点 ONNX，双级等价最大误差 `3.29e-5`，40 图 PTQ 池只来自 train；尚无 HBM、INT8 精度、S100P/千问并发数据。所有相关报告固定 `target_vehicle_deployment_eligible=false` 和 `motion_authorized=false`；`roadwork_*_alignment.json` 保持 `pending`，最终仍需目标车低机位 validation/test、雷达/深度冗余与实板验证。

RoadObstacle21/ObstacleTrack v2.0.0 用于一次性跨域诊断，不回流训练或阈值。Zenodo CC BY 4.0 归档的官方 MD5、全包 SHA-256、成员 CRC、442 张图和 30 张公开 validation 真值均已复核；标签 0/1/255 分别表示自由道路/障碍/忽略。ROADWork epoch21 使用先前源域冻结的静态/动态阈值 `0.23/0.32`，在 30 图上像素 P/R/F1/IoU=`0.0390/0.3309/0.0698/0.0361`，45 个真值连通区只触碰 6 个；GOOSE 障碍模型使用既有 `0.20/0.20` 得到 `0.1095/0.4281/0.1744/0.0955`，触碰 10/45。两者大量预测连通区与真值零重叠，公开 validation 已打开且类别不含速度，因此既不能继续据此调参，也不能证明动态避障或运动安全。

LostAndFound 只进入非商业研究分支。镜像标签归档已以 TFDS 的 37,756,896 字节和 SHA-256 `53b6d3ab...e9ac` 双重锁定，CRC 全通过；实包 split 为 1,036/1,203，共 2,239 帧，并按“地点+序列号”检查 train/test 零交叉。该数量与当前 TFDS 一致、与论文/镜像 README 的 2,104 帧不一致，报告必须同时披露。官方 labelTrainId 仅将真正 hazard 归为 2，free 为 1；background、void 和标为 random non-hazard 的细物体均从 hazard/free 指标排除。许可禁止再分发和任何商业用途（包括衍生物），所以训练结果也只能用于非商业研究/比赛评估，绝不替换量产障碍权重。图像包必须在 SHA-256=`307f6600...2b18` 完整通过后，才可生成可视复核、序列划分和研究模型。

定点 Range 图像/标签覆层明确看到道路 free mask 覆盖普通散落落叶，而 hazard 是凸起的儿童/玩具目标。故该数据只对二值 road-hazard 障碍头语义完整，不能作为 leaf/litter 的背景负样本；若以后构造共享多头数据，必须对未标的 leaf/litter 头使用 ignore，而不是零标签。2,949 个 hazard 连通区在 640 长边下约 32.4% 最大边小于 8 px；全体 hazard 像素 y≥264。转换器因此以序列为原子从官方 train 派生 validation，冻结 y=256 以下道路带并输出 `1024×384`，使用 393,216 像素（640² 的 96%）同时保留 0.5 横向缩放。这只是候选数据策略；真实 S100P 编译形状、延迟、DDR 与 Qwen 并发仍必须单独测量。

同一批严格隔离帧还将 GOOSE 障碍语义归并为静态/动态两类，生成 train 108 图、validation 32 图。公开诊断集中动态障碍像素 IoU/Recall 为 0.587/0.796，但静态设施实例 mAP50 只有 0.0478；树冠、植被和细杆结构会产生大面积或碎片化误铺。它只适合验证“分割→接地带→多帧局部占据层”接口，不适合作为无雷达冗余的安全避障训练集。

为验证 S100P 上减少模型数量的路线，`tools/prepare_shared_student_yolo.py` 会把 TACO 二值垃圾分割与**同帧合并**后的 GOOSE leaf/static/dynamic polygon 转为一个四类 YOLO 分割数据集。脚本按图像 SHA-256 命名和跨 split 查重，拒绝五列检测框混入分割训练；训练清单按数据源等量重采样，验证/测试保持唯一，并额外生成 `dataset_val_taco.yaml`、`dataset_val_goose.yaml` 等分域评估入口。TACO 公布轮廓有 5 个坐标最多约一个源像素越界，脚本仅对已审计的 `[-0.0025, 1.0025]` 数值裁边，更大错误仍会失败。

```powershell
python tools/prepare_shared_student_yolo.py `
  --taco data/taco_binary_seg `
  --goose-leaf-report data/goose_leaf_yolo_strict/conversion_report.json `
  --goose-obstacle-report data/goose_obstacle_yolo_strict/conversion_report.json `
  --output data/shared_public_seg
```

当前公开合并集为 1,191 张唯一训练图、2,166 条平衡训练记录、233 张验证图和 216 张冻结 TACO test。它只能回答“单个 nano 分割模型是否比三模型级联更值得上板”：TACO 图没有完整标出障碍/落叶，GOOSE 图也没有 TACO 的垃圾 taxonomy，未标类别可能作为负样本造成域间抑制。最终共享模型必须加 `--vehicle` 接入严格发布器生成的四类实车数据，并保证每张实车图同时完整复核 `litter/leaf/static_obstacle/dynamic_obstacle`，不能用公开合并指标冒充实车效果。

## 标注规范

- 垃圾优先实例 polygon，边界允许 2-3 px 误差；被遮挡时标可见区域。
- 多片相连且无法分开时标为一个 leaf pile；相隔明显则分实例。
- 最小有效目标：在 640 输入上短边低于 4 px 时不承诺检测，应通过相机视角/分辨率保障清扫距离内像素尺寸。
- 障碍 box 的底边必须落在真实接地点；截断目标标记 `truncated`。
- 同帧可同时存在垃圾 mask 和障碍 box，类别互斥但图层不互斥。
- 冻结 val/test 中每个 `litter/leaf` 实例记录 `distance_m`；距离来自同步深度/雷达或经标定的地面测量，不能用待验模型自己的距离估计充当真值。
- 每段视频分别记录 `backlight/wet/leaf_pile/shadow` 等工况标签；禁止把一次采集所有视频的标签并集复制到每帧，从而制造虚假的难例覆盖。
- 10% 数据双人复核；核心测试集 100% 复核并记录争议裁决。

## 训练策略

1. COCO 预训练权重初始化 YOLO11n-seg。
2. 公开垃圾数据预训练，类别统一为 6 类。
3. 实车数据微调；前 10-20 epoch 可冻结 backbone，随后全部解冻。
4. 小目标友好：保留 640 基线，对远距需求评估 960 或分块 ROI；不要仅依赖过强 Mosaic。
5. 增强覆盖曝光、运动模糊、雨滴、色温、阴影和轻透视；禁止会改变地面物理语义的无约束增强。
6. 用大模型/大分割模型离线自动标注，再由人复核；在线部署仍用 nano student。
7. 每轮从连续实车视频采集高熵帧、误报帧和跟踪不稳定帧，形成主动学习闭环。
   实际审核队列按模型 letterbox 后的短边像素标记 ≤6 px tiny/≤12 px small，并在同一
   capture group 内标记“前后存在而中间消失”的候选掉帧；二者只决定人工审核顺序，
   不成为真值。冻结 test 在模型推理和时间窗口计算之前跳过，严禁主动学习回流。

## 评估与阈值

`tools/evaluate_detection.py` 使用类别一致 + IoU 阈值的显式匹配，并以非零退出码表示未达 95%。阈值只在 validation 上扫描，test 只运行一次最终配置。

目标车四类闭环使用更严格的四段式工具：发布器先生成物理分离且带锁定哈希的 `ground_truth_val.json`/`ground_truth_test.json`；`predict_vehicle_validation.py` 用最终 S100P HBM 在不读取真值的情况下只生成 validation 低底阈预测，语义 leaf 模型还逐图保存哈希锁定的 `uint16/65535` 稠密概率；`select_vehicle_thresholds.py` 只允许打开 validation 真值，YOLO 类按实例分数冻结阈值，语义 leaf 则直接对稠密概率与人工 polygon union 做像素扫描；`predict_frozen_vehicle_test.py` 不读取任何真值，只对 `frozen_test.json` 中哈希未变的帧输出模型预测；`evaluate_vehicle_acceptance.py` 才打开 test-only 真值并核对 `dataset_lock.json`，计算垃圾 box、落叶实例 mask、静动态障碍像素占据、空路面误报、距离分桶和工况切片。任一概率旁路哈希、输入哈希、帧集合、推理底阈、validation 约束、HBM 模型身份、模型协议、运行后端或阈值来源不符都会使严格验收失败。

除主指标外必须保存：PR 曲线、置信度直方图、混淆矩阵、每类/每距离/每天气统计、最差 100 个 FN 与 FP。对于清扫车，漏检和误把障碍当垃圾的代价不同，安全相关类别的 Recall 优先级高于漂亮的总 mAP。

联合数据训练时，权重和阈值都按“最差域优先”选择：`tools/select_cross_domain_checkpoint.py` 在每个验证域分别计算 mAP，以最小域 mAP50-95 为第一排序键；`tools/select_cross_domain_threshold.py` 冻结一套全局置信度阈值，以各验证域中最低 F1 为主目标，并可要求每个域都满足最低 Recall。TACO 与 RoLID 的 test 只用于最终独立报告，不能参加权重或阈值选择。

## 95% 的现实判断

“≥95%”只有在类别、距离、尺寸、IoU 和测试场景明确时才可达且可证。开放世界任意垃圾在任意距离达到 95% 并不现实。可执行承诺应写成：在规定相机、0-6 m 清扫工作区、目标最小像素尺寸和六类 taxonomy 下，冻结实车测试集 P/R/F1 均 ≥0.95；工作区外只作为提示，不进入自动清扫决策。
