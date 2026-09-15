# 视觉地图与节能路线预览合同

## 状态

这是独立 `cleaner-vision` 内已经实现并通过主机单元测试的离线合同，尚未在 S100P
部署，也没有 APP/ROS 2 endpoint。它不授权车辆运动。

## 地图融合输入门

`VisionMapBridge.ingest()` 接收严格校验的
`cleaner.vision-detections/1.0`，并额外要求：

- `frame_seq` 严格递增；
- 采集单调时间不倒退；
- 消息年龄不超过配置门限；
- `position.valid=true`；
- `position.frame="map"`；
- 定位置信度、地面 z 高度满足策略；
- class 必须在版本化 map-role 文件中；
- 候选垃圾消息必须带模型 SHA-256。

任一条件失败时不写地图。二维 bbox 本身永远不能生成 map 点。

## 地面交点定位

`CalibratedGroundLocalizer` 取检测框下边缘中心作为地面接触像素，使用已验收的针孔
内参和 camera→base_link 外参求射线—道路平面交点，再用相机采集时刻查询严格单调
的车体 PoseBuffer，把点转换到 `map`。它不会使用发布时刻代替采集时刻。

标定文件协议是 `cleaner.camera-ground-calibration/1.0`。加载时必须通过：

- 图像宽高、焦距、主点和完整外参几何校验；
- 有效道路平面及置信度；
- 至少 4 个未参与拟合的独立地面控制点；
- 独立验证 mean/P95/max 米制误差一致；
- P95 与最大误差不超过部署门限；
- 文件内容 SHA-256 绑定。

运行时分辨率不一致、接触像素落入车罩遮挡区、射线不与前向有效地面相交、PoseBuffer
为空、插值间隔过大或外推超时，都返回带明确原因的 `position.valid=false`。

## 障碍地图

静态和动态障碍写入独立概率层。当前消息没有传感器 map 原点与已验证可见地面 mask，
所以桥只调用 `update_obstacle_endpoints()`：

- 通过检测阈值的端点立即达到规划阻断概率；
- 宽度以保守 3×3 cell footprint 表示；
- 静态端点使用多帧确认时钟；
- 动态层按真实经过秒数衰减；
- 不写任何传感器—端点自由射线；
- 不会削弱或清除沿途已有占据。

将来只有当相机位姿、可见地面和遮挡 mask 同步并通过标定验收，才能使用带自由射线
的完整投影接口。

## 垃圾候选和晋升

模型检测先进入有 TTL 的 candidate layer，规划器完全忽略该层。晋升证据必须精确
绑定最新候选的：

- `track_id`；
- 类别；
- 模型 SHA-256；
- 采集单调时刻；
- map 坐标；
- 定位方法。

并显式给出 `traversable_surface=true`、`within_cleaner_capacity=true`、
`hazard_clear=true`、定位标准差和非空验证来源。证据过旧、与最新观测不一致、定位
不确定度超限或候选未达到多帧确认时，晋升失败。

## 路线预览

`build_energy_route_preview()` 复用栅格 A*、近障代价、转向代价、扫盘耗电和多目标
exact/beam 路线搜索，输出：

```json
{
  "schema": "cleaner.energy-route-preview/1.0",
  "execute": false,
  "motion_authorized": false,
  "dispatch": null,
  "plan_id": "...",
  "full_plan_sha256": "...",
  "summary": {
    "path_length_m": 0.0,
    "total_turn_deg": 0.0,
    "estimated_time_s": 0.0,
    "estimated_energy_wh": 0.0
  },
  "legs": [],
  "controller_commands_withheld": 0
}
```

预览包含路径 waypoint、地图 lineage/revision、能耗/时间摘要和完整内部计划哈希，
但有意不返回 `commands`。真实执行必须等待相机、定位、安全包络、下位机 ACK 和整车
验收完成后，由单独的任务/安全状态机授权。

## 控制原语与现有高层协议预览

`build_controller_primitive_preview()` 对完整、哈希绑定的 `RoutePlan` 再做一次独立状态机
校验，然后以 `cleaner.route-controller-preview/1.0` 返回仅供审计的原语：

- `turn`：有符号角度和角速度；
- `drive`：距离、速度、是否正在清扫、速度区和近障起点；
- `set_cleaner`：扫盘/清扫机构启停；
- `target_reached`：软件检查点，必须绑定本路线段内最后一次清扫 drive 的 ACK；
- `stop`：唯一且必须为最后一个硬件原语。

校验器要求命令 ID 从 0 连续、所有硬件原语都需要正超时 ACK、清扫 drive 与当前清扫机构
状态一致、速度不超过路线 profile、route segment 不倒退/跳号、清扫机构在最终 stop 前
关闭。即使篡改后重新计算 `plan_id`，这些状态机约束仍会拒绝不一致计划。返回值固定：

```text
execute=false
confirmed=false
motion_authorized=false
dispatch=null
```

`build_follow_route_preview_request()` 再把同一 `plan_id` 绑定到已有且已验收的
`follow_route / 0x0103`，交给 `cleaner-ai` 的结构化入口时仍只产生预览信封且不写 outbox。
这里没有宣称 MCU 二进制传输或 ACK executor 已接入；未来 route executor 必须按
`route_id` 取回哈希完全一致的原语清单，并在每个硬件动作 ACK 后才进入下一条，只有绑定
清扫 drive 完成 ACK 的 `target_reached` 才允许提交地图清除。

调用方不应分别调用规划器来生成路线摘要和控制原语，因为两次调用之间的地图修订可能
变化。`build_route_planning_preview_bundle()` 只规划一次，并从同一个 `RoutePlan` 原子地
导出 `energy_route_preview`、`controller_primitive_preview` 和
`follow_route_preview_request`。构造器会再次断言三者 `route_id` 相同、路线与原语的
`full_plan_sha256` 相同，并把输入地图的 lineage/revision 固定在 bundle 顶层。返回协议为
`cleaner.route-planning-preview-bundle/1.0`，所有执行和运动字段仍固定为 false/null。
