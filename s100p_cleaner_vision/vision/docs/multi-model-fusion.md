# 四模型基线与可选五模型候选融合合同

`fuse_candidate_evidence` 只围绕 `search` 的稳定 track 组合辅助证据，输出仍是候选，
不是清扫点或运动许可。

- `search` 提供候选框、track ID 和经校准得到的位置；
- `refine` 只改变候选的细分类提示，不替换 SEARCH 定位；
- `surface` 在 SEARCH 框底边中心附近采样可通行概率和有效像素比例；
- `obstacle` 不与垃圾框混成一个类别，单独进入静态/动态障碍地图层；
- bbox 融合要求 source、frame ID、frame seq、capture monotonic timestamp 和图像尺寸
  全部相同；不同帧必须先有显式光流/位姿补偿，当前实现直接拒绝；
- 每项辅助证据都绑定模型 SHA-256；过期帧、重复 surface track、跨模型版本混合均拒绝；
- surface 阈值通过后仍缺 `within_cleaner_capacity` 和 `hazard_clear`，所以
  `promotion_ready=false`、`motion_authorized=false` 固定不变。

这一步解决“模型输出可以如何组合”，没有把 APP/ROS 接口、障碍安全认证、目标车型标定
或真实相机效果误报为已完成。

地图提交使用 `VisionMapBridge.ingest_multimodel()` 把同一采集帧的 SEARCH 事件、
OBSTACLE 事件及障碍足迹作为一次事务提交。两个模型允许有不同 SHA 和各自 track
命名空间，但 source、frame ID、frame seq、capture monotonic time、图像尺寸必须完全
一致。地图只推进一次时间、只衰减一次动态层，并在报告中分别记录 search/obstacle
模型 lineage；禁止把两个同帧模型事件先后调用单事件接口，也禁止把上一帧 SEARCH 与
当前帧 OBSTACLE 拼成一次地图更新。

`MultiModelCycleRunner` 将调度、各角色推理、同帧融合和地图事务组合成一次在线周期。
它保留不超过 500 ms 的“上一 SEARCH 帧是否有候选”状态用于决定下一帧是否值得运行
辅助模型，但 REFINE/SURFACE 的实际证据仍必须与当前 SEARCH 同帧。surface 稠密概率
只在 SEARCH 框底边均匀采样，并排除相机自遮挡像素。周期报告携带各角色事件、模型
lineage、surface 耗时、融合、地图和调度状态；类本身没有 MCU publisher，固定
`motion_authorized=false`。

`cleaner-vision-multimodel` 现将上述 runner 封装为独立进程。它读取经过文件存在性和
SHA-256 校验的四角色 HBM plan，以实时节拍循环离线图片，并逐帧写
`cleaner.vision-multimodel-cycle/1.0` JSONL。例如在板端 HBM 文件准备好之后：

```bash
cleaner-vision-multimodel \
  --plan /opt/cleaner-vision/config/board-plan.json \
  --input /opt/cleaner-vision/testdata \
  --output /var/lib/cleaner-vision/multimodel-cycles.jsonl \
  --fps 10 --frames 300
```

当前入口名称中的 `multimodel` 不代表板端验收完成：模板 plan 仍故意使用占位 SHA，
没有真实 `.hbm` 时会在加载阶段失败；该入口也故意不实例化 map bridge 或标定投影器，
因此检测位置保持无效，报告中的 `live_camera_validated`、
`map_localization_validated`、`board_concurrency_validated` 和
`motion_authorized` 均为 false。它的用途是阶段 B 的四模型板端回灌与并发测量，不是
真实相机服务的替代品。

服务也接受一个可选 `leaf` 二值语义 HBM，从而形成五角色计划。落叶概率图按冻结阈值
与最小连通面积转成 `fallen_leaf_patch` polygon，再走与其他检测相同的跟踪和定位合同。
落叶不依赖通用垃圾搜索触发，但必须与 SURFACE 同帧运行；调度组合固定为
`OBSTACLE+LEAF+SURFACE`，SEARCH 保持到相邻周期。支持面证据不再采样 leaf polygon
内部：密集落叶本身遮住了下方路面，让可见表面模型在叶片像素上识别“隐藏道路”在
语义上自相矛盾。当前改为在 polygon 外侧即时上下文环中确定性采样默认 257 点，环半径
按短边 10% 计算并限制在 6–48 px；平均硬质可清扫面概率和有效样本比例均需 ≥0.80。
超出图像的环样本计为无效，缺少 polygon 时不退化为 bbox 底边而直接令门禁失败。
失败时仍保留诊断标注，但禁止写入垃圾地图。默认落叶/表面均假设 5 FPS，过载时均降为
2 FPS，critical 模式关闭，障碍 15 FPS 假设不变。模板为
`config/board_benchmark_plan_five_role_TEMPLATE_NOT_VALIDATED.json`，其中占位 SHA 和
`converted=false` 明确表示它尚不是可执行实板计划。五角色计划还必须显式携带
`cleaner.vision-leaf-surface-gate/1.0` 全部参数；缺字段、额外字段、旧的 polygon 内
采样方法或非 hardscape 支持语义都会在 HBM 加载前失败。运行周期会把同一组参数写入
门禁报告，避免代码默认值静默改变地图准入行为。

历史通用 surface 模型把 gravel/soil 也当作机器人可通行区域，这不能等价于道路清扫车
的可清扫硬质路面。`config/experimental_hardscape_context_candidate_v1.json` 登记了排除
fallen-leaf/gravel/soil 的新实验头，但它在 47 张公开外部诊断图上仅保留 1/23 正帧、
0/24 负帧，且唯一通过项人工复核位于草地。因此它没有替换当前候选，更没有地图、HBM
或目标车资格。共享一个 MobileNetV3 骨干的双语义头虽比两个独立模型少约 46.17% 参数，
但两次试验的 leaf 留出 F1 都显著低于独立基线，故未导出、未登记为部署候选；参数量
下降也不得外推为板端时延或功耗下降。
