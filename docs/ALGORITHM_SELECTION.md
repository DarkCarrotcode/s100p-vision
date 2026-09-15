# 算法与开源实现选型

## 推荐组合

### 1. 垃圾：YOLO11n-seg 或 YOLOv8n-seg

选择理由：

- nano 级模型易做 640×640 INT8 固定形状量化，S100/S100P 官方 Model Zoo 已提供 Ultralytics YOLO 检测和分割全链路参考。
- 实例分割比单纯框更适合落叶堆、纸片、塑料膜；扫盘路径可直接利用地面掩膜。
- 对长尾垃圾不要照搬 TACO 60 类。比赛关心“能否发现并清扫”，先合并为 6 个动作相关类别可显著减少数据饥饿。
- 训练阶段可由 `n -> s` 做 teacher/student 蒸馏；部署仍用 n 模型。

备选：

- YOLO11n detect：速度与部署风险最低，适合第一周打通闭环，但落叶堆的几何精度较差。
- RT-DETR/开放词汇模型：可做离线自动标注教师，不建议作为稳定在线主模型。
- U-Net/轻量语义分割：适合整片落叶区域，但实例与类别处理、BPU 后处理接口需要额外工作。

公开小路障专项对照并未改变“量产优先 nano/共享骨干”的原则。LostAndFound 道路带实验按预注册规则在 nano 与 small 间选择：YOLO11s-seg `epoch39`、阈值 0.30 在派生 validation 的 IoU≥0.25 组件 F1 为 0.9428，比 nano 高 0.0224，刚好达到升档线；但一次性官方 test 的组件 P/R/F1 只有 0.7935/0.5575/0.6549，泛化明显失败。small 的约 32.9 GFLOPs 又是 nano 约 9.8 GFLOPs 的 3.36 倍。因此它只作为非商业离线教师/板端预算上界候选：若 S100P 与千问并发不合格应回退 nano，若精度不合格则必须增加目标车训练域和新密封 test，而不是在已打开的公开 test 上继续挑模型。

### 2. 动态障碍：同一检测器扩展通用类别 + ByteTrack

初期可直接保留 COCO 的 person/bicycle/car/motorcycle/truck 类，用 ByteTrack/匈牙利匹配做短时跟踪与速度判定。若垃圾模型只输出 6 类，可并行使用一个极低频通用障碍模型，或训练一个联合 head。动态与静态语义必须进入不同地图层，避免行人离开后留下永久障碍。

### 3. 可通行清扫面：PP-LiteSeg-STDC1，BiSeNetV2 作为对照

检测到垃圾不等于车辆能够清扫。护栏外、绿化带、台阶上和封闭区域内的垃圾必须在生成清扫目标前被拒绝。首选方案是用目标车低机位数据训练二类 `traversable/nontraversable` 的 PP-LiteSeg-STDC1；PaddleSeg 官方将 PP-LiteSeg定位为实时语义分割模型，其轻量解码器适合作为 384×640 或更低分辨率的表面门禁。BiSeNetV2 可作为 PyTorch/ONNX 对照，MMSegmentation 官方部署表明确列出其 ONNXRuntime 支持。

目前 D-Robotics 的 S100P Ultralytics 示例明确覆盖 YOLO11/YOLOv8 Detect、Seg、Pose 和 CLS，但官方清单中没有现成的可通行道路专项模型。因此 PP-LiteSeg/BiSeNetV2 只能先视为候选：必须导出固定形状 ONNX、用 OpenExplore 编译并核对算子，再在 S100P 与千问并发条件下测 INT8 精度、P95 延迟、BPU/内存和功耗，不能引用桌面或其他芯片速度代替。

运行时门禁已经实现为模型无关的二值 PNG/数组接口：leaf 实例按可见 polygon 面积统计，box-only 垃圾按底部接触带统计，默认要求至少 80% 落在可通行面；失败只阻止写入可清扫层，不阻止障碍更新。目标车模式逐帧校验尺寸、二值取值和 SHA-256，并要求独立的冻结验证证据。公共数据人工 polygon 只能做诊断，不能授权实车运动。

为在目标车数据到来前验证这条路线，项目已增加第三个轻量对照：LR-ASPP/MobileNetV3-Large（3.22M 参数、384×640、二类 logits）。GOOSE 250/32 张严格序列隔离实验在源域原分辨率得到 traversable IoU=0.8332、nontraversable recall=0.9607，ONNX 数值等价通过；但 RoLID 单帧跨域 IoU/nontraversable recall 下降到 0.4067/0.8908。因此它适合数据转换、阈值、ONNX 和运行门禁的可复现基线，不是首选方案已经改变，也不构成 S100P 或目标车放行结论。最终仍应在同一目标车冻结集上比较 PP-LiteSeg-STDC1、BiSeNetV2 和 LR-ASPP，再以约束满足、HBM 实测资源和延迟共同选型。

### 4. 地图：几何 IPM + log-odds 2D 占据栅格

已知相机内参、安装高度和俯仰角后，把掩膜/框底边投影到地面。车辆位姿来自轮速计、IMU、GNSS/SLAM；每帧对射线自由空间和终点占据做 log-odds 贝叶斯更新。优势是：

- 不增加神经网络推理负担；
- 结果可解释，可直接转 ROS `nav_msgs/OccupancyGrid`；
- 静态、动态和垃圾三层具备不同生命周期；
- 方便用毫米/厘米级地面标定板检查几何误差。

视觉只承担“局部语义障碍层”。大于 20,000 m² 的全局建图推荐成熟 SLAM：有 2D 激光雷达用 slam_toolbox/Cartographer；有 3D 雷达与 IMU 用 FAST-LIO2/Point-LIO；只靠单目 RGB 可做 ORB-SLAM3 定位实验，但不应作为安全占据图的唯一来源。

## 值得使用的 GitHub 项目

| 项目 | 用途 | 采用方式 | 注意事项 |
|---|---|---|---|
| D-Robotics/rdk_model_zoo_s | S100/S100P 的 YOLO Detect/Seg 转换与板端推理 | 直接作为量化部署参考 | 官方建议 C++ 测性能；Python API 较慢 |
| D-Robotics/rdk_model_zoo | 新版统一 Model Zoo、Ultralytics 输出协议 | 核对 NV12 输入、输出节点和后处理 | 分支随平台变化，固定 commit 后再复现 |
| PaddlePaddle/PaddleSeg（PP-LiteSeg） | 可通行清扫面二值语义分割 | 目标车低机位数据训练；候选 384×640 STDC1 | 尚未在本项目 S100P 编译/实测，不能直接声称板端可用 |
| open-mmlab/mmsegmentation（BiSeNetV2） | 路面二值分割对照、ONNX 导出 | 与 PP-LiteSeg 做目标车冻结集和板端资源比较 | 框架支持 ONNX 不等于 S100P 算子与性能已通过 |
| pedropro/TACO | 野外垃圾 COCO 实例分割数据 | 预训练、类别合并、工具验证 | 仅 1500 图且域差异大，不能证明实车 95% |
| gicait/pLitter | 路侧塑料垃圾与定位思路 | 补充街道塑料样本、参考主动学习 | 类别偏塑料，地区/相机域不同 |
| xq141839/RoLID-11K | 11,565 张 1080p 行车记录仪路侧垃圾 | 车载小目标预训练与独立域测试 | 单类框标注、80% 以上为小目标，且不是本车低机位 |
| hlwang1124/GMRPD | 3,896 张地面机器人 RGB-D、可行驶区与 18 类路面异常 | 障碍/可行驶区离线教师与 RGB-D 基线 | 不是垃圾 taxonomy；需要深度相机和作者数据下载 |
| starwit/waste-detection | `waste/cigarette/leaves_dense/leaves_sparse` 四类训练工程 | 参考稠密/稀疏落叶标签定义与 DVC 实验管理 | 数据和最佳权重在受限 DVC SSH 远端，不能视为开箱公开数据 |
| GOOSE Dataset | 机器人/非结构化道路 RGB 的 64 类像素标注，含 `leaves`、`debris` 与多种障碍 | 验证轻量语义头、可行驶性和障碍接口；CC BY-SA 4.0 | 官方把 `leaves` 归入 Vegetation，不能当作待清扫落叶；leaf 模型只作协议测试件 |
| LostAndFound | 低位车载相机道路小障碍 train/test 像素标注 | 独立 `road_hazard` 研究教师；`(0,256,2048,1024)→1024×384` 道路带 | 非商业研究许可且禁止数据/衍生物商业使用；不穷尽标注落叶/垃圾；small 官方 test 组件 Recall=0.5575，不能授权避障或复用 test 调参 |
| Toxic Plants/Fallen Leaves (Roboflow) | 105 张道路落叶目标检测图，CC BY 4.0 | 可作小型 SEARCH 检测/预标注对照 | 只有框、样本很小且网页导出要求登录；不能训练覆盖率 mask，也尚未纳入可复现产物 |
| kwonyongjae/fallen-leaves (Roboflow) | 59 张单类实例分割图，CC BY 4.0；41/12/6 划分 | 当前最贴近 leaf mask warm-start 的公开候选 | 页面无类别文字定义且导出要求登录；取得并逐图审计前状态为 `pending`，不能训练发布 |
| Qunmasj-Vision-Studio/Fallen_leaf218 | GitHub 页面描述 408 张单类道路落叶分割集 | 仅作候选来源线索 | 已锁定 commit `c01d93f`：18 张演示 PNG、3 个脚本，0 标签/数据 YAML/许可证/权重；README 又与 3395 图训练日志矛盾，外部 KDocs 未给出可审计直链 |
| share2code99/leaf_detection_yolo11_c3k2_faster_cglu | 页面声称 408 张道路落叶数据、改进 YOLO11 和 0.923 mAP | 不进入训练 | commit `9e8b1a7` 只有 18 个文档/效果图文件，0 代码、标签、YAML、权重和 LICENSE；正文又声称 5000 图，并复用 Fallen_leaf218 的 KDocs 链接，指标不可复现 |
| RdIC/RdOC road-scene garbage | 论文中的道路垃圾像素分割，明确包含 `leaves`、塑料、烟头、石块等 | 若作者提供原始图、mask 和许可，可作 leaf/路面垃圾语义 warm-start | 未找到官方公开下载、数据专用许可证或 detached-vs-living 标注规则；论文图片和 IoU 不能代替数据审计，当前为 `pending` |
| jeremy-rico/litter-detection | YOLOv8 + TACO 示例 | 参考训练骨架与已有权重 | 社区 demo，不作为最终工程依赖 |
| ByteTrack | 多目标跟踪 | 动态障碍短时 ID 与速度估计 | 必须用实车帧率重新调阈值 |
| slam_toolbox / Cartographer | 2D 全局建图 | 与激光雷达/里程计融合 | 视觉语义栅格作为 costmap layer |
| ORB-SLAM3 | 视觉定位/稀疏地图 | 没有雷达时做研发基线 | 单目尺度/动态场景对安全地图不够稳健 |

## 不推荐的捷径

- 仅拿 TACO 训练后宣称“准确率 95%”：公开结果显示小目标垃圾是困难问题，域外泛化更差。
- 使用 60 类垃圾 taxonomy：大量类别样本不足，且对清扫动作没有收益。
- 用大模型逐帧识别垃圾：延迟、稳定性、可量化性都不满足安全感知；千问适合任务分解和交互，不进入制动闭环。
- 单目深度直接替代障碍传感器：尺度、透明物、反光和域偏移会形成安全盲区。
- 把检测框中心投到地面：应该使用掩膜最低带或框底边接地点，否则高目标距离偏差很大。

## 参考链接

- https://github.com/D-Robotics/rdk_model_zoo_s
- https://github.com/D-Robotics/rdk_model_zoo
- https://github.com/PaddlePaddle/PaddleSeg
- https://github.com/open-mmlab/mmsegmentation
- https://github.com/pedropro/TACO
- https://github.com/gicait/pLitter
- https://github.com/xq141839/RoLID-11K
- https://github.com/hlwang1124/GMRPD
- https://github.com/starwit/waste-detection
- https://goose-dataset.de/
- https://universe.roboflow.com/toxic-plants/fallen-leaves-tph84/dataset/4
- https://universe.roboflow.com/kwonyongjae/fallen-leaves/dataset/1
- https://github.com/Qunmasj-Vision-Studio/Fallen_leaf218
- https://doi.org/10.1007/s12200-022-00004-9
- https://github.com/jeremy-rico/litter-detection
- https://github.com/ifzhang/ByteTrack
- https://github.com/SteveMacenski/slam_toolbox
- https://github.com/UZ-SLAMLab/ORB_SLAM3
