# 许可证与部署边界

本页是工程门禁摘要，不是法律意见。任何“指标通过”都不能覆盖数据、代码或模型权重的许可证限制。

| 资产/链路 | 当前依据 | 本仓库允许的用途 | 产品化前置条件 |
|---|---|---|---|
| LostAndFound 图像、标注及其训练权重 | 数据集随附条款：署名；仅非商业研究；禁止原始或修改数据集再分发；禁止数据及衍生物商业使用 | 比赛/非商业研究、算法诊断；与商业候选物理和清单隔离 | 不能用这条数据线直接产品化；需换为有明确商业训练权的目标车数据重新训练、冻结验证/test |
| Ultralytics 代码、预训练权重及用其训练产生的模型 | 官方许可页当前说明默认为 AGPL-3.0；闭源、嵌入式、机器人、商业或不完全开源的 R&D 需相应商业许可 | 在满足 AGPL-3.0 的完整开源方案中使用，或作为尚未产品放行的研究候选 | 闭源/商业整车应取得适用的 Ultralytics Enterprise/R&D 书面许可，或改用许可证适配的训练/模型方案并重新建立全部精度与部署证据 |
| D-Robotics `rdk_model_zoo_s` 导出补丁 | 仓库 `LICENSE` 与导出脚本头为 Apache-2.0 | 固定 commit、保留许可声明，用于拆分头 ONNX/HBM 工具链 | 继续保留 NOTICE/许可证；实机使用仍受底层 OpenExplore/RDK 软件条款约束 |
| TACO、RoLID、pLitter、GOOSE、ROADWork 等公开来源 | 各来源分别审核，不因“GitHub 可下载”自动获得商业权 | 只按各自语义与许可证登记结果进入对应实验 | 每一来源都需完成版本、原文件哈希、许可证、标注本体、可再分发性和商业衍生权审查 |
| 目标车自行采集数据 | 尚未取得完整数据权属/被摄主体/场地文件 | 在项目授权范围内采集和内部标注 | 明确数据控制者、场地授权、隐私脱敏/保留周期、标注外包权属及训练/交付权利 |

官方参考：

- Ultralytics licensing：<https://www.ultralytics.com/license>
- Ultralytics legal documents：<https://www.ultralytics.com/legal>
- D-Robotics Model Zoo S：<https://github.com/D-Robotics/rdk_model_zoo_s>

## 失败关闭规则

1. LostAndFound 候选在所有报告和运行入口中保持 `commercial_training_or_deployment=false`、`target_vehicle_deployment=false`、`motion_authorized=false`。
2. 研究权重、研究校准图和商业候选不得复制到同一“默认上车模型”目录；部署清单必须绑定模型、转换报告、验证报告、许可证作用域和 SHA-256。
3. 任何数据源缺少可审计许可证、标签定义或原文件身份时，状态只能是 `pending`/`rejected`，不能作为负样本、教师、初始化权重或精度证据绕过门禁。
4. 换训练框架、基础权重或数据源后，旧验证/test、阈值、量化精度和 S100P 性能结论均不得继承。
