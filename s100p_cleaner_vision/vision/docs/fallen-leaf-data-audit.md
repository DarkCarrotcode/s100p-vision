# 落叶外部数据源审计

日期：2026-09-08

## 结论

目前有一个可复现的**密集落叶覆盖块预训练源**：GOOSE ID 5；但没有找到可直接纳入
发布训练集、同时覆盖稀疏单片落叶和目标车辆域的数据源。外部候选均不能支撑“真实车辆
可用”的结论，因此 `fine_grained_fallen_leaf_model` 和 `target_vehicle_accuracy` 继续为
`false`。

## GOOSE / GOOSE-Ex ID 5

官方 labeling policy 明确把 ID 5 定义为道路/小径等平坦表面上、已经遮住底层表面的
fallen-leaf patches，并只要求标注面积至少 400 px² 的块。此前仅凭它位于 Vegetation
分组就判成活体植被是不正确的。项目已有严格序列隔离数据、二值语义 ONNX、
冻结阈值和 GOOSE-Ex 外部平台评估，因而无需再下载 25 GB 归档。

这个修正只恢复 `fallen_leaf_patch_pretraining` 资格：小块和单片叶可能没有真值；人工复核
还看到少量附着植被/歧义 mask；Alice 外部 F1 只有 0.243，并且没有目标清扫车画面。
对应 ONNX 已登记为 `config/optional_leaf_coverage_candidate_v1.json`，尚无 HBM、板端并发
测量或地图清扫目标授权。

## Roboflow `kwonyongjae/fallen-leaves`

页面声明为 CC BY 4.0、59 张实例分割图、单类 `fallen-leaves`，41/12/6 划分，
并在生成版本时拉伸到 640×640。下载需要登录或新建账号，本次没有使用用户账号、
没有创建 API key，也没有绕过登录。

为验证语义，下载了无需登录即可访问的三张 200×150 公开预览。三张均是室内白纸或
桌面上人工摆放的带枝叶植物，不是道路上的落叶。它们已被明确拒绝用于训练、验证和
指标计算；保留约 32 KiB 只是为了让审计可复核。

## `ilyalyovwork/leaves`

固定审计 commit `2c4ee4111a08ece91c172d782b01351e1d240603`。README 声称作者手工
标注了 36 张道路落叶照片并报告 street 验证 Jaccard 0.809。仓库的 29 个文件中没有
原始图、真值 mask 或 `street_leaves_unet11.pt`，只有代码、notebook 和 13 张已叠加
预测颜色的绘图。因此：

- 场景外观与道路落叶任务相关，可作为定性 hard-case 参考；
- 不能重做 train/val 划分或复算 Jaccard；
- 已叠加预测的 PNG 不能反向充当真值；
- 不能作为 S100P 可部署模型来源。

13 张图的定性联系表保存在
`H:\00000shijue\data\ilyalyovwork_leaves_predictions_contact.jpg`。完整临时 clone
仅用于审计，记录证据后应删除，避免额外占用约 174 MB。

## `Qunmasj-Vision-Studio/Fallen_leaf218`

固定审计 commit `c01d93f66e25c7b55960d1f4c079f1f90ce3a248`。README 宣称 408 张
分割图，但 Git 树的 23 个文件只有截图、README 和应用脚本，没有训练图、分割标签或
权重。因此拒绝把它当作可复现数据集或模型仓库。

## 后续数据门槛

落叶模型进入发布候选集合前至少需要：

1. 目标相机安装高度和俯角下的连续路段采集，并按连续序列/日期划分，禁止相邻帧泄漏；
2. `fallen_leaf`、`leaf_pile` 与绿植叶、草地、阴影、路面裂纹等 hard negative 同时标注；
3. 保留实例 mask 或至少可审计多边形，以支持清扫覆盖率和地面接触带定位；
4. 单列远距离小目标、逆光、湿路、运动模糊、密集落叶和车辆自遮挡指标；
5. 用固定阈值报告 box/mask AP、precision、recall、F1 与按路段的漏检率；
6. 目标车实测通过前，外部数据指标只能标记为预训练或诊断证据。

机器可读审计记录见 `evidence/fallen_leaf_source_audit_2026-09-08.json`。
