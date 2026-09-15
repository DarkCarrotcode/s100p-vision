# 摄像头实装后的整车联调与运行 Agent 作业手册

版本：1.0  
编写日期：2026-09-10  
适用系统：RDK S100P + Jetson Orin Nano + 轮趣底盘 + EXEED 四路 GMSL2 相机  
主要读者：摄像头、S100P 和 Jetson 已安装到车上后，继续完成寻路、APP、整车联调和交付的开发 Agent

## 0. 这份文档解决什么问题

本文不是“摄像头接上后直接开车”的启动说明，而是后续 Agent 的分阶段作业合同。Agent 必须先证明每个上游输入真实、坐标一致、消息可追溯，再逐级打开地图写入、路线提交和车辆运动。任何阶段失败都停留在当前阶段，不允许通过修改一个 `ready=true`、关闭校验或跳过测试来继续。

最终职责固定为：

- **S100P**：四路相机采集、去畸变、垃圾/落叶识别、障碍物提取、跟踪、二维平面地图、覆盖/目标路线规划、SenseVoice、Qwen 和动作白名单。
- **Jetson Orin Nano**：面向 APP 的网关、ROS 1 定位和车辆状态、路线执行状态机、速度/位置控制、底盘驱动和电机控制。
- **APP**：任务创建、语音/文字/区域选择、路线预览、用户确认、执行状态、告警、取消和急停入口。
- **板间 UART**：只传任务、状态、稀疏障碍物、路线摘要/航点和 ACK；不传视频、点云、完整高分辨率栅格、PWM 或轮速闭环。

预期闭环为：

```text
APP
  │ 网络：任务、确认、取消、急停、状态
  ▼
Jetson APP Gateway
  │ CLNR UART：app.request / vehicle.state / execution.status
  ▼
S100P cleaner-ai + cleaner-vision + map/planner
  │ CLNR UART：app.response / route.preview / route.commit /
  │            lower.command / obstacle.alert / speed.limit / health
  ▼
Jetson route executor + fwd_control + wheeltec_robot
  │
  ▼
STM32 / 电机 / 清扫机构
```

## 1. 后续 Agent 开工前必须理解的当前真实状态

### 1.1 已经完成并应保留

- S100P 的 SenseVoice、Qwen、`cleaner-ai`、APP API、动作白名单和 `cleaner.lower-command/1.0` 已验收，非必要不得重装或替换。
- S100P UART2 已在实际启动 DTB 中启用，设备为 `/dev/ttyS2`，115200 8N1。
- Jetson J12 UART1 的实际设备是 `/dev/ttyTHS0`，不是 `/dev/ttyTHS1`。
- 当前物理线为：

  | S100P J24 | Jetson J12 | 作用 |
  |---|---|---|
  | Pin 8 UART2_TX | Pin 10 UART1_RXD | S100P → Jetson |
  | Pin 10 UART2_RX | Pin 8 UART1_TXD | Jetson → S100P |
  | Pin 9 GND | Pin 9 GND | 共地 |

- 初期 `V/P/S` 文本协议已经通过：`S` 得到 `ACK,S`，`V,0.05,0.0` 得到 `ACK,V,0.050000,0.000000`，1 秒后得到 deadman 自动停车事件，最终 `S` 再次得到 ACK。
- Jetson 当前文本进程为 `/home/wheeltec/s100p_bridge/uart_vps_receiver.py`，当前实际参数 `_port:=/dev/ttyTHS0`。
- 曾经的故障根因是 `uart_vps_receiver.py` 和 `receive_s100p.py` 同时读取 `/dev/ttyTHS0`。临时 CLNR 原始监听器已停止，源文件保留。以后严禁任何两个进程同时打开板间 UART。
- S100P 上已经有垃圾、静态障碍和通用动态障碍 HBM 候选、离线地图桥、路线预览、速度治理、标定、HBN IPC、目标数据采集和大量单元测试。
- 当前代码中的路线输出仍是**预览合同**，没有自动取得整车运动授权。

### 1.2 尚未完成，不能误报

- 四路目标相机尚未全部稳定出流。
- 还没有最终 Sensor/ISP、供应商 profile、`extra_mode`、VC 和 stream-on 的逐路实测收据。
- 还没有目标车四路内参、畸变、`camera → base_link` 外参及运动状态下定位误差报告。
- 现有垃圾 HBM 是公共数据候选，未通过目标车独立测试，不得直接视为生产模型。
- `cleaner-vision.service` 当前主要入口仍是图片目录回放，不是已完成的四路 HBN 常驻采集服务。
- `cleaner.hbn-nv12-frame/1.0`、地图和路线代码已经实现，但真实 HBN helper 仍需绑定最终相机 vflow/profile。
- APP 视觉接口尚未实现。
- CLNR 正式板间协议代码存在，但尚未完成两板同时运行和整车验收；当前运行的是 V/P/S 初期文本协议。
- Jetson 的覆盖路径桥是候选实现，真实 ROS topic、VRPN 坐标系和 `PositionCommand` 消息仍需现场确认。
- 最近一次 Jetson SSH 在部署后偶发 `kex_exchange_identification: read: Connection reset`；网络和 22 端口可达，但无人值守部署前必须查明并完成重连/重启后的持久性验收。

## 2. 固定硬件角色与安装后第一张收据

四路角色不再重新分配：

| 扩展板端口 | 物理 link | 零件号 | 运行角色 | 第一用途 |
|---|---:|---|---|---|
| `J2100_A` | 0 | `704001945AA` | `front` | 正前障碍、垃圾、路线 |
| `J2100_B` | 1 | `702000865AA` | `front_left` | 左前障碍、垃圾、转弯盲区 |
| `J2100_C` | 2 | `702000865AA` | `front_right` | 右前障碍、垃圾、转弯盲区 |
| `J2100_D` | 3 | `704001942AA` | `rear` | 倒车障碍、车尾观察 |

安装人员必须在两只 `702000865AA` 的外壳、车体端线束和扩展板端线束上同时贴耐久的 B/左前、C/右前标签。相机位置、俯仰角、横摆角、高度或裁剪分辨率一旦改变，该路外参立即失效。

后续 Agent 开工时，先生成一份不可覆盖的 `installation_receipt.json`，至少保存：

- 车架编号、安装日期和复核人；
- 每路端口、物理 link、料号、序列号/可读标识、方位和线束标签照片哈希；
- 相机安装高度及相对于 `base_link` 的粗测位置；
- 最终紧固状态；
- 扩展板 D2000、J2001 12 V、各路 PoC 电流和温度；
- S100P、Jetson 软件版本和当前启动镜像/DTB 哈希；
- `front/front_left/front_right/rear` 的原始样帧及 SHA-256。

这张收据只证明“装的是哪一只”，不证明相机已标定或允许运动。

## 3. 后续 Agent 的总执行原则

1. 先读现有文档和代码，再改动；不重新安装已验收的 ASR/Qwen/底盘栈。
2. 每次只改变一个层级：相机 → 标定 → 感知 → 地图 → 规划 → 板间协议 → APP → 运动。
3. 所有配置和模型用 SHA-256 绑定，生成新文件，不覆盖旧证据。
4. 车辆运动前必须先完成架空测试，再完成封闭场地低速测试。
5. 任何预览都固定 `execute=false`、`confirmed=false`、`motion_authorized=false`、`dispatch=null`。
6. 相机断流、位姿过期、地图过期、UART 心跳丢失、路线哈希不一致或 APP 急停时均 fail-closed：停止或保持当前位置。
7. 文本 V/P/S 和 CLNR 二进制协议不能同时运行；切换协议必须先停止旧进程并用 `fuser/lsof` 确认串口无人占用。
8. 不用原始视频证明定位，不用检测框证明地图坐标，不用 outbox/ACK 证明车轮实际执行。
9. 不把视觉当成唯一碰撞安全传感器。最终行驶仍需要超声、雷达、触边或同等级独立近场安全输入。
10. 后续 Agent 只有在需要断电插线、摆放标定板/地面点、架车、按硬急停或观察车轮时才请求人工操作；其余软件盘点、备份、实现和回归应直接完成。

## 4. 阶段 0：冻结现有基线并恢复可管理性

### Agent 要做

1. 连接 S100P 和 Jetson，记录系统、网络、服务、进程、磁盘和串口占用。
2. 先处理 Jetson SSH 偶发 KEX reset，检查 `sshd` 日志、连接限制、残留会话、资源和启动状态；未经授权不刷机。
3. 备份 Jetson `/home/wheeltec/s100p_bridge`、覆盖路径桥、APP 网关和 ROS launch/config。
4. 备份 S100P `/etc/cleaner-ai.env`、当前视觉 release、相机拓扑、DTB 和 systemd 单元。
5. 建立一份 `baseline_manifest.json`，记录文件哈希、服务状态和版本。
6. 运行既有回归，确认摄像头安装没有破坏语音、语义和 UART。

### 必跑检查

S100P：

```bash
systemctl is-active cleaner-ai
systemctl show cleaner-ai -p NRestarts -p MainPID -p MemoryCurrent
ss -ltnp | grep ':8088'
grep '^2:' /proc/tty/driver/serial
fuser -v /dev/ttyS2 2>&1 || true

cd /opt/cleaner-ai/current
PYTHONPATH=/opt/cleaner-ai/python python3 -m unittest discover -s tests -v
```

Windows 健康检查：

```powershell
Invoke-RestMethod http://192.168.137.10:8088/v1/health
```

Jetson：

```bash
uname -a
cat /etc/nv_tegra_release 2>/dev/null || true
pgrep -af 'uart_vps_receiver|receive_s100p|uart_bridge_node|interboard'
fuser -v /dev/ttyTHS0 2>&1 || true
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_HOSTNAME=localhost
rosnode list
rostopic info /cmd_vel
```

### 通过标准

- `cleaner-ai` 健康、既有 17 项测试通过、`NRestarts=0`；
- UART 两边真实注册；
- 当前联调阶段每侧 UART 只有一个占用者；
- Jetson `/cmd_vel` 的真实订阅者仍包含 `/wheeltec_robot`；
- 两板重连不依赖临时终端常驻。

## 5. 阶段 1：四路相机逐路 bring-up

### Agent 要做

1. 先只读核对运行设备树：MAX96712、I2C3、MIPI RX4 和 vcon 路由。
2. 每次只启用一路 PoC/profile，从 A 到 D 分别记录：link lock、Serializer ID、Sensor/ISP I2C 响应、真实 mode、VC、DT、宽高、FPS、stride、时间戳来源和 10 分钟稳定流。
3. 不遍历未知 `extra_mode`，不盲写 reset/MFP/I2C 寄存器。若现有 ISX031/IMX623 profile 仍在 Sensor 初始化处失败，要求供应商给出对应料号的 Sensor/ISP 地址、alias、reset/FSYNC MFP、时钟和 stream-on 表。
4. 先单路稳定，再双路，最后四路；前左/前/前右形成时间配对，rear 可异步供倒车障碍使用。
5. 在最终 HBN vflow 输出 NV12 后，把真实 profile 写入新的拓扑文件，不修改 `*_TEMPLATE_NOT_VALIDATED.json` 来冒充通过。
6. 完成 HBN helper：它唯一拥有 MAX96712/VIN/ISP/VPS 和取还帧生命周期，通过 `/run/cleaner-vision/hbn-frames.sock` 输出 `cleaner.hbn-nv12-frame/1.0`。

### 必跑门禁

```bash
cd /opt/cleaner-vision/current
PYTHONPATH=. python3 -m cleaner_vision.probe --pretty

PYTHONPATH=. python3 -m cleaner_vision.hbn_preflight \
  --topology /etc/cleaner-vision/hbn_topology.json \
  --catalog config/installed_camera_extra_modes_20260910.json \
  --check audit

PYTHONPATH=. python3 -m cleaner_vision.hbn_preflight \
  --topology /etc/cleaner-vision/hbn_topology.json \
  --catalog config/installed_camera_extra_modes_20260910.json \
  --check probe --port J2100_A

PYTHONPATH=. python3 -m cleaner_vision.hbn_preflight \
  --topology /etc/cleaner-vision/hbn_topology.json \
  --catalog config/installed_camera_extra_modes_20260910.json \
  --check capture
```

### 通过标准

- A/B/C/D 各自具有独立实流证据，不能由 A 外推其他端口；
- 每路分辨率、格式、VC、物理 link 和角色唯一且与安装收据一致；
- 连续 10 分钟无解串重置、I2C 错误、取帧泄漏或时间倒退；
- 前三路处于共同 VIN 时间域，实测配对偏差不大于 20 ms；未验证 FSYNC 时仍保持 `hardware_synchronized=false`；
- 断开并恢复一只相机时，helper 有界重连，不拼接断流前后的帧；
- `--check capture` 真正返回 0 后才进入标定阶段。

## 6. 阶段 2：四路去畸变、外参和坐标系闭环

### 6.1 内参和畸变

对每路相机在最终原生分辨率、ISP、裁剪和缩放设置下独立采集标定图片。每路至少 20 个有效视角，其中至少 15 个拟合、至少 5 个完全独立验证；同一图片或同一内容哈希不得跨集合。

示例：

```bash
cd /opt/cleaner-vision/current
PYTHONPATH=. python3 -m cleaner_vision.intrinsic_calibration \
  --calibration-dir /data/cleaner-vision/calibration/front/checkerboard_fit \
  --validation-dir /data/cleaner-vision/calibration/front/checkerboard_validation \
  --output /data/cleaner-vision/calibration/front/intrinsic_report_v1.json \
  --camera-id front \
  --lens-model opencv_fisheye \
  --board-columns 9 --board-rows 6 --square-size-m 0.030 \
  --evidence-scope target_vehicle --reviewer operator_name
```

`opencv_fisheye` 或 `brown_conrady` 必须由实际独立验证误差决定，不按“看起来是广角”猜测。

既有软件门为：拟合 RMS ≤ 1.0 px、独立验证 P95 ≤ 1.5 px、最大 ≤ 3.0 px、横纵覆盖均不少于 65%。

### 6.2 地面外参

地面点必须在去畸变后的原生图上点选。车体坐标统一：`base_link` 的 x 向前、y 向左、z 向上。每路建议至少 12–20 个拟合地面点和 8 个独立验证点，覆盖近、中、远和左右边缘。

```bash
PYTHONPATH=. python3 -m cleaner_vision.ground_extrinsics_calibration \
  --input /data/cleaner-vision/calibration/front_ground_points_v1.json \
  --report /data/cleaner-vision/calibration/front_ground_report_v1.json \
  --camera-output /data/cleaner-vision/calibration/front_camera_extrinsics_v1.json

PYTHONPATH=. python3 -m cleaner_vision.calibration_publish \
  --report /data/cleaner-vision/calibration/front_ground_report_v1.json \
  --camera /data/cleaner-vision/calibration/front_camera_extrinsics_v1.json \
  --output /etc/cleaner-vision/front_ground_v1.json \
  --source-name front-camera-rigid-install-v1
```

现有发布门为地面定位独立验证 P95 ≤ 0.15 m、最大 ≤ 0.30 m。对垃圾接触点若该误差仍不足以可靠进扫盘，应在靠近后执行二次观测，而不是放宽地图门限。

### 6.3 S100P `map` 与 Jetson VRPN `world` 对齐

寻路能否执行取决于这一项。Agent 必须确认：

- Jetson 实际位姿 topic，候选为 `/vrpn_client_node/agent3/pose`；
- Jetson `PositionCommand` topic，候选为 `/drone_1_planning/pos_cmd`；
- `quadrotor_msgs/PositionCommand` 的字段和单位；
- VRPN `world` 的 x/y/yaw 正方向；
- S100P `base_link/map` 的原点和方向；
- 两坐标系之间固定的二维刚体变换 `T_world_map`；
- 相机采集时刻如何查询与插值 Jetson 位姿。

用至少 6 个分散的独立地面控制点拟合变换，再用未参与拟合的点验证。建议把平面变换独立验证 P95 控制在 0.10 m 内，并且不能大于实际清扫宽度和路径容差允许值。该数值是现场建议门，Agent 应根据车辆尺寸、扫盘宽度和位置环表现冻结最终验收值。

禁止把 `planner_to_world` 留为示例中的全零值，除非实测证明两个坐标系完全重合。

### 通过标准

- 四路分别有不可覆盖的内参、去畸变和外参报告；
- B/C 相机交换后旧配置会被 `camera_id + serial/port + SHA` 拒绝；
- 静态点从像素投影到 `base_link`、再随同步位姿投影到 `map/world` 的全链路误差合格；
- 位姿缺失、外推超时、分辨率变化、机盖遮挡或射线不与有效地面相交时，输出 `position.valid=false`；
- 车辆轻微振动和低速运动序列上也完成独立误差验证。

## 7. 阶段 3：目标车数据、模型重训和真实多路性能

### Agent 要做

1. 先按不同日期、天气、路线和相机角色采集目标域数据；默认 2 组三相机画面/秒，rear 另记录其时间关系。
2. 覆盖干燥/湿地、阴影、逆光、落叶堆、塑料袋/瓶罐、误报负样本、行人、车辆、柱体、垃圾桶和路障。
3. 按整次路线/采集组冻结 train/validation/test，禁止把相邻帧随机拆分。
4. 只使用 train 训练/PTQ，只使用 validation 选阈值和模型，test 一次性打开后不得反向调参。
5. 当前公共数据 HBM 仅作为预标注候选；人工复核目标车真值后重新训练/微调并转换 HBM。
6. 垃圾搜索输出进入 TTL candidate layer；只有多帧稳定、地面定位、可通行表面、清扫能力和危险复核均通过时才晋升。
7. 障碍物和垃圾继续分层。垃圾类别不能替代人/车/路障的碰撞占据。

目标数据采集：

```bash
PYTHONPATH=/opt/cleaner-vision/current \
python3 -m cleaner_vision.hbn_dataset_capture \
  --topology /etc/cleaner-vision/hbn_topology.json \
  --catalog /opt/cleaner-vision/current/config/installed_camera_extra_modes_20260910.json \
  --socket /run/cleaner-vision/hbn-frames.sock \
  --output /data/cleaner-vision/captures/route_001 \
  --duration-s 900 --sampling-hz 2
```

冻结数据前保留至少 2 GiB 空间，不把重复大数据重新搬回 Windows H 盘。

### 四路运行调度基线

当前候选四路预算为：

| 角色 | front_left | front | front_right | rear |
|---|---:|---:|---:|---:|
| 障碍推理 | 3 Hz | 8 Hz | 3 Hz | 4 Hz |
| 垃圾搜索 | 1 Hz | 3 Hz | 1 Hz | 1 Hz |

总计上限 24 次模型作业/秒。相机可以 24/30 FPS 采集，但每路只保留长度 1 的最新帧槽，拥塞时丢旧帧，不能排队积累延迟。此频率是公开图片候选，不是目标车最终值；必须用四路真实 NV12、Qwen、SenseVoice、跟踪、去畸变、地图和规划同时运行重新测定。

### 通过标准

- 报告 mAP50、mAP50-95、macro P/R/F1、每类 AP/P/R、误检/漏检和分场景指标；
- 目标车 test 数据和阈值完全冻结且无 capture-group 泄漏；
- 四路 + Qwen + SenseVoice 下记录 FPS、P50/P95/P99、掉帧、RSS、ION/BPU、温度和服务重启数；
- 连续 8 小时无 OOM、无持续内存增长、相机断流可恢复；
- 目标车障碍召回和垃圾精度门未通过时，保持 `motion_authorized=false`，不得用公共数据成绩替代。

## 8. 阶段 4：二维障碍地图和寻路

项目场景限定为公路、人行道、广场等近似平整硬质地面，因此以二维占据地图为主，不要求复杂三维重建。但二维简单不等于可以忽略坐标、车辆外形和动态障碍。

### 8.1 地图层

至少维护：

- 静态障碍占据层；
- 动态障碍及短时预测层；
- 车辆 footprint 膨胀后的不可通行层；
- 未观测/过期区域；
- 垃圾候选层；
- 已晋升可清扫目标层；
- 清扫完成但等待复核层。

在没有同步相机原点、可见地面 mask 和遮挡 mask 前，只写障碍端点/足迹，不用相机到障碍之间的射线清除 free-space。单目看不到障碍背面，视觉地图不是安全认证地图。

障碍分割必须优先使用 polygon 下包络投影为多个地面接触点，不能把宽障碍压缩为 bbox 底边中心一个点。

### 8.2 两类路线

Agent 要分别实现和验收：

1. **区域覆盖路线**：对 APP 选定的多边形/近矩形区域生成牛耕式覆盖路径，车道间距由有效清扫宽度决定，边界 margin 至少包含半车宽、定位 P95、控制跟踪 P95 和固定安全余量。
2. **垃圾目标路线**：对已晋升的垃圾目标按地图障碍、转向代价、清扫耗能和距离排序，生成接近点、清扫段和离开段；目标不能位于膨胀障碍或未知区域内。

现有候选代码包括：

- `sanitation_vision/global_navigation.py` 和 `tiled_mapping.py`；
- `cleaner_vision.map_bridge`、`route_efficiency_benchmark`、`route_primitive_preview`；
- `incoming/cleaner-path-planning-jetson-s100p-v2.0.0/s100p_planner/coverage_geometry.py`；
- Jetson `cleaner_coverage_bridge` 的 TCP/ROS1 候选。

后续 Agent 不应平行维护两套互不兼容的规划器。应选定一个主路线模型，将覆盖路线、目标路线统一转换为同一个版本化 `RoutePlan`，并原子导出：

```text
cleaner.route-planning-preview-bundle/1.0
  ├─ energy_route_preview
  ├─ controller_primitive_preview
  └─ follow_route_preview_request
```

### 8.3 路线身份和提交门

每条路线必须绑定：

- `route_id`；
- `full_plan_sha256`；
- `map_lineage` 和 `map_revision`；
- 相机/标定/模型哈希；
- 起点位姿和位姿时刻；
- footprint、安全 margin 和速度包络版本；
- 有效期；
- 用户确认对应的 `request_id`。

APP 预览后若地图 revision、起点、障碍物或速度包络改变，旧路线必须失效并重新预览，不能只复用相同 `route_id`。

### 8.4 Jetson 路线执行

先现场核验：

```bash
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_HOSTNAME=localhost

rostopic type /drone_1_planning/pos_cmd
rosmsg show quadrotor_msgs/PositionCommand
rostopic type /vrpn_client_node/agent3/pose
rostopic hz /vrpn_client_node/agent3/pose
rostopic info /cmd_vel
```

覆盖路径桥的安全默认值保持：

- `auto_start=false`；
- VRPN pose 超过 0.50 s 未更新即取消；
- waypoint 超时即取消；
- 活动路线不能被新 TCP/UART 路线替换；
- cancel、节点退出和完成时发布当前位置保持/零速度；
- `/coverage/start` 只能启动已验证且哈希匹配的路线。

候选容差 `xy=0.08 m`、`yaw=0.15 rad`、停留 `0.30 s` 不能直接当最终参数。Agent 必须先做定位静止噪声、直线、转向和位置环过冲测试，再冻结符合车辆尺寸的值。

### 8.5 动态重规划

路线运行中出现新障碍时：

1. S100P 发布有 TTL 的 `obstacle.alert` 和新的 `map_revision`；
2. Jetson 先限速或停车并回复执行状态；
3. S100P 从当前新鲜位姿重新规划；
4. 新路线获得新 `route_id/hash`；
5. APP 自动模式策略或人工确认通过后提交；
6. Jetson 不自动恢复旧路线。

### 寻路通过标准

- 离线回放中所有路线均不穿越膨胀障碍或未知区；
- 预览永远不产生 `/cmd_vel` 或 `PositionCommand`；
- 架空状态验证 start/cancel/reset、位姿过期和 waypoint 超时；
- 低速封闭场地依次验证直线、90° 转向、S 弯、覆盖路线、目标接近和动态障碍重规划；
- 路线完成必须由 Jetson 执行状态和车辆位姿证明，不能由“S100P 已发送”证明；
- 清扫目标只有在绑定路线段 ACK 且清扫后复看确认后才从地图清除。

## 9. 阶段 5：从 V/P/S 切换到正式 CLNR 板间协议

### 9.1 切换前硬规则

当前 V/P/S 只是初期底盘联调。正式任务层使用：

```text
S100P：cleaner_vision.interboard_bridge / cleaner-interboard.service
Jetson：uart_bridge_node.py + interboard.py
```

切换时执行：

```bash
# Jetson：先停止文本协议和所有监视器
pkill -TERM -f '/home/wheeltec/s100p_bridge/uart_vps_receiver.py'
pkill -TERM -f '/home/wheeltec/s100p_bridge/receive_s100p.py'
pkill -TERM -f '/home/wheeltec/s100p_bridge/raw_monitor.py'
fuser -v /dev/ttyTHS0 2>&1 || true

# S100P：停止任何手工串口探针
fuser -v /dev/ttyS2 2>&1 || true
```

不要把上述 `pkill` 命令放进同一个包含相同字符串的远程 shell 长命令中，以免匹配并终止自身；正式部署应改用 systemd 单元名或精确 PID。

### 9.2 正式协议需要补齐的内容

当前 `cleaner.interboard/1.0` 实现只允许：

```text
hello, heartbeat, app.request, app.response,
lower.command, ack, nack, status
```

要完成整车，还需通过向后兼容升级或严格 payload 子类型补齐：

- `vehicle.state`；
- `execution.status`；
- `vision.status`；
- `obstacle.alert`；
- `speed.limit`；
- `map.obstacle_delta`；
- `route.preview`；
- `route.commit`；
- `route.cancel`。

若增加顶层 `kind`，建议发布 `cleaner.interboard/1.1` 并保留 1.0 解码兼容测试；不要在不改版本和测试的情况下悄悄扩展白名单。

每个方向必须有独立 sequence、CRC32、最大长度、TTL、ACK、重试、`request_id` 幂等和断线重同步。路线提交必须绑定 `route_id + full_plan_sha256 + map_revision`。

### 9.3 正式协议验收

- 10 分钟 heartbeat 零误动作；
- 10000 个随机长度/分片/粘包/CRC 损坏帧测试，损坏帧全部丢弃或 NACK；
- 同一 `request_id` 重试不会重复启动路线；
- heartbeat 丢失后 Jetson 在冻结门限内停止；
- 重连后旧运动任务不自动恢复；
- 每侧 `fuser` 永远只显示一个正式桥 PID；
- UART 上不出现 V/P/S 文本和 CLNR 帧混流。

## 10. 阶段 6：APP 端完整集成

### 10.1 目标拓扑

最终 APP 连接 Jetson，不直接把任意网络字段解释为电机指令。Jetson APP Gateway 负责认证、连接管理、任务状态和 UI 数据聚合；需要 S100P 语义处理的请求，经 CLNR 白名单转发到板内 `http://127.0.0.1:8088`。

现有 S100P 桥只允许以下 API：

```text
GET  /v1/health
GET  /v1/actions
POST /v1/semantic/plan
POST /v1/command
POST /v1/safety/stop
```

Agent 不得增加“执行 shell”“任意 URL 转发”或任意 ROS topic 发布接口。

### 10.2 APP 页面和状态模型

APP 至少实现：

1. **设备页**：Jetson、S100P、四路相机、定位、UART、视觉模型、底盘和急停状态。
2. **任务页**：语音/文字任务、区域选择、垃圾目标选择、清扫模式和遍数。
3. **地图页**：车辆位姿、已观测区、静态/动态障碍、垃圾候选、已确认目标和路线预览。
4. **确认页**：显示路线长度、预计时间/能耗、风险告警、地图 revision 和计划哈希摘要；用户确认后才提交。
5. **执行页**：当前 waypoint/route segment、速度、任务状态、暂停、恢复、取消和返航。
6. **诊断页**：延迟、帧率、掉帧、温度、模型版本、标定版本和最近错误。

统一状态机建议：

```text
DRAFT
  → PLANNING
  → PREVIEW_READY
  → WAITING_CONFIRMATION
  → COMMITTED
  → ACCEPTED
  → RUNNING
  → SUCCEEDED
       ├→ FAILED
       ├→ CANCELLED
       └→ SAFETY_STOPPED
```

APP 不能把 HTTP 200、UART ACK 或 `queued_to_outbox` 显示成“清扫完成”。完成必须来自 Jetson 执行器状态，并与相同 `request_id/task_id/route_id` 关联。

### 10.3 关联 ID

整条链路固定传递：

```text
APP request_id
  → task_id
  → route_id + full_plan_sha256 + map_revision
  → target_id / track_id
  → lower-controller request_id
  → Jetson execution_id
```

日志和 UI 必须能用 `request_id` 查到完整因果链。

### 10.4 语音和文字

语音输入继续使用 SenseVoice/Qwen 现有合同。推荐流程：

1. APP 上传 PCM/WAV；
2. S100P 返回 ASR 文本和 `execute=false` 语义计划；
3. APP 展示识别文字、区域和动作；
4. 用户确认；
5. APP 使用相同 `request_id` 提交 `/v1/command`；
6. S100P 白名单复核；
7. 路线规划完成后再次展示路线预览；
8. 只有路线确认和安全门通过才允许 Jetson 执行。

不要让 Qwen 直接输出速度、PWM、GPIO 或任意脚本。

### 10.5 地图和视觉数据

UART 只适合低频、稀疏元数据。APP 地图更新可以通过 Jetson 聚合：

- 1–5 Hz 车辆状态；
- 1–5 Hz 路线进度；
- 变化触发的障碍/垃圾 delta；
- 低频视觉健康；
- 路线预览只在变更时发送。

**原始四路视频不能通过 115200 UART。** 如果 APP 必须看 S100P 相机视频，Agent 必须先建立独立 IP 数据链路，例如 S100P 与 Jetson 之间的以太网/USB 网络，再让 Jetson 反向代理低码率 H.264/JPEG。没有该链路时，APP 只能显示 Jetson 自有相机视频或 S100P 发送的检测框/地图元数据，不能承诺四路实时视频。

调试图像必须按需打开、限帧、限分辨率，不与控制通道共用队列。

### 10.6 摇杆

实时摇杆留在 Jetson 本地，不经过 Qwen，也不经过可靠任务队列。协议必须包含：

- `lease_id`；
- 单调 `seq`；
- `sent_at_ms`；
- `ttl_ms <= 150`；
- `deadman=true`。

Jetson 200–300 ms 收不到新摇杆帧即归零。S100P 的 `speed.limit` 和 `obstacle.alert` 可以进一步限速/停车，但不得提高 APP 请求速度。

### 10.7 APP 验收用例

Agent 至少自动化以下用例：

- Token 错误、过期和重连；
- 健康页部分组件离线；
- 语音只预览，不执行；
- 文字任务确认后只执行一次；
- 相同 `request_id` 重发幂等；
- 路线预览后地图变化导致确认失效；
- APP 断网时摇杆停止；
- APP 断网时已确认自主任务按冻结策略继续或停车，策略必须明确；
- 取消、暂停、恢复和返航；
- 软件急停绕过 Qwen；
- UART 断链、相机断流、VRPN 过期、障碍出现和底盘失败均能显示准确状态；
- 任何 `preview=true` 都不会产生运动 topic。

## 11. 阶段 7：分级整车运动验收

### 11.1 车辆架空

1. 验证 `/cmd_vel` 的正负方向和左右轮方向。
2. 验证文本协议低速直行/转向/停车，作为底盘基础诊断；正式 CLNR 上线后不再运行文本进程。
3. 验证 CLNR `route.preview` 不转轮。
4. 验证 route commit 后的 start/cancel、deadman、UART 断线和 VRPN 过期。
5. 验证清扫机构单独启停，不同时做高速车轮测试。

### 11.2 封闭平地，速度不超过 0.05 m/s

1. 直行 0.5–1 m 后停车；
2. 左右原地/小半径转向；
3. 单 waypoint 到位；
4. 两到四个 waypoint；
5. 无障碍矩形覆盖；
6. 放置静态软障碍，验证路线绕行；
7. 人工移入动态障碍，验证限速、停车和重规划；
8. 放置一个容易识别的垃圾目标，验证“发现—预览—确认—接近—清扫—复看”。

每一步都记录真实位姿、目标位姿、控制输出、停止距离、UART 状态和视频证据。失败后先发急停/停车，不在故障现场继续追加运动命令。

### 11.3 提高速度前

必须实测并冻结：

- 满载/空载制动减速度；
- 控制总延迟 P99；
- 视觉观测年龄 P99；
- 四路障碍推理周期；
- 通信和执行延迟；
- 定位和地图误差；
- 动态障碍可能闭合速度；
- 独立近场传感器触发距离。

用这些实测值重新计算速度包络。当前 `0.8 m/s` 只是由正前 8 Hz 和 0.10 m 空间采样导出的开发上限，不是实车许可速度。

### 11.4 最终场景验收

至少覆盖：

- 公路、人行道、广场三类平整地面；
- 直射阳光、阴影、逆光、黄昏；
- 干地和轻度湿地/反光；
- 稀疏垃圾和落叶堆；
- 窄通道、柱体、垃圾桶、路障；
- 行人横穿和车辆靠近；
- 相机短时遮挡/断流；
- APP 断网和恢复；
- UART 断线和恢复；
- 定位短时丢失；
- 任务取消、返航和急停。

## 12. 阶段 8：一键启动、恢复和长期运行

### 12.1 S100P 服务顺序

建议最终拆分为：

```text
cleaner-ai.service
cleaner-camera-hbn.service
cleaner-vision.service
cleaner-interboard.service
```

依赖关系：

- camera helper 先通过 HBN capture preflight，再创建帧 socket；
- cleaner-vision 等待帧 socket、模型和合格标定；
- cleaner-interboard 等待 cleaner-ai 健康及 UART 独占；
- 任一视觉门失败时可以保留语音/APP健康查询，但对 Jetson 公布速度上限 0，禁止自动路线提交。

不要直接安装仓库中的 `cleaner-vision.service` 示例后就宣称实流服务完成；当前 `service.py` 仍以图片目录回放为主要输入，后续 Agent 必须先接入 HBN frame source 和多相机调度器。

### 12.2 Jetson 服务顺序

建议最终拆分为：

```text
roscore
VRPN / 定位
wheeltec_robot / fwd_control
cleaner_coverage_bridge / route executor
cleaner_s100p_uart_bridge
cleaner_app_gateway
```

启动运动前必须确认：

- VRPN 位姿新鲜；
- 底盘驱动订阅正确；
- UART heartbeat 正常；
- S100P 视觉/标定/地图健康；
- 当前路线哈希与地图 revision 一致；
- 急停释放且无障碍停车覆盖；
- APP 确认有效。

### 12.3 故障策略

| 故障 | 必须动作 |
|---|---|
| Jetson 收不到 UART heartbeat | 停车，旧任务不自动恢复 |
| S100P 相机断流 | 受影响方向速度上限归零或停车 |
| S100P 模型/地图过期 | 禁止新路线，正在运行路线按安全策略停车 |
| VRPN pose 超时 | 取消路线并保持/停车 |
| APP 摇杆断流 | 200–300 ms 内归零 |
| APP 自主任务页面断线 | 按已冻结策略继续或停车，并保留服务器任务状态；不得猜测 |
| 路线 hash/revision 不匹配 | 拒绝执行并要求重新预览 |
| 近场传感器/触边触发 | 独立硬停止优先于软件 |
| cleaner-vision 崩溃 | systemd 可重启，但重启后不得自动恢复旧运动任务 |

### 12.4 长稳验收

至少完成：

- 8 小时四路相机 + 三 HBM + SenseVoice + Qwen + APP + UART + ROS 并发；
- 100 次 APP 任务创建/取消；
- 100 次路线预览，其中未确认路线零运动；
- 30 次断网/重连；
- 30 次 UART 进程重启；
- 20 次单路相机断流恢复；
- 多次整机冷启动，服务顺序和 fail-closed 行为一致；
- 检查内存增长、温度、BPU/ION 错误、ROS 队列堆积和 systemd 重启次数。

## 13. 每阶段必须交付的证据

后续 Agent 不应只回复“已经完成”。每阶段至少提交：

- 修改文件和 SHA-256；
- 修改前备份及回滚命令；
- 实际运行命令和退出码；
- 服务、进程和串口唯一占用状态；
- 机器可读 JSON 报告；
- 关键日志；
- 标定/模型/地图/路线 lineage；
- 测试统计及失败样例；
- 当前仍未通过的门；
- 是否允许进入下一阶段；
- 是否允许运动，默认答案为否，只有完整门禁通过才改变。

建议最终建立：

```text
/data/cleaner-vision/evidence/<date>/<stage>/
/var/lib/cleaner-app/tasks/
/var/lib/cleaner-route/plans/
```

大图片和预测文件优先保留板内已校验副本；Windows H 盘只保留代码、配置、摘要、少量示例和清单，避免再次占满。

## 14. 后续 Agent 的完成定义

只有同时满足以下条件，才能说“整个项目可以运行”：

- 四路相机冷启动后自动稳定出流；
- 四路标定和 map/world 坐标变换均在目标车独立数据上通过；
- 目标车垃圾和障碍模型通过冻结 test；
- 四路感知、地图、规划与 ASR/Qwen 并发稳定；
- APP 可以预览、确认、取消、急停并查看准确状态；
- CLNR 正式协议完成 CRC、ACK、TTL、幂等、断线和重连验收；
- 路线执行严格绑定 route hash 和 map revision；
- Jetson 的 VRPN、PositionCommand、fwd_control 和电机链完成实车验证；
- 独立近场安全链、硬急停和制动距离通过；
- 多次冷启动和 8 小时长稳通过；
- 所有“建议设计”已变成实际代码、服务和可复查证据。

## 15. 可直接交给后续 Agent 的总提示词

```text
你接手的是 RDK S100P + Jetson Orin Nano 无人清扫车在摄像头完成实车安装后的最终联调。

请先完整阅读：
1. H:\00000shijue\s100p_cleaner_vision\vision\docs\POST_CAMERA_INSTALL_AGENT_COMMISSIONING_GUIDE.md
2. H:\000s100p\01\docs\VISION_AGENT_HANDOFF.md
3. H:\00000shijue\s100p_cleaner_vision\vision\docs\CAMERA_RIG_EXEED_PRESET.md
4. H:\00000shijue\s100p_cleaner_vision\vision\docs\TARGET_CAMERA_CALIBRATION.md
5. H:\00000shijue\s100p_cleaner_vision\vision\docs\HBN_CAPTURE_IPC.md
6. H:\00000shijue\s100p_cleaner_vision\vision\docs\map-route-api.md
7. H:\00000shijue\s100p_cleaner_vision\vision\docs\S100P_JETSON_ORIN_NANO_UART_INTEGRATION_REPORT.md
8. H:\000s100p\01\docs\app-api.md

最终职责固定：S100P 负责相机、视觉、地图、规划、ASR/Qwen 和动作验证；Jetson 负责 APP 网关、ROS1 定位、路线执行和电机。APP 最终连接 Jetson。原始视频不走 UART。

当前 V/P/S 文本协议已经完成 S、V=0.05 m/s、deadman 和最终停车测试。Jetson 实际板间串口是 /dev/ttyTHS0，S100P 是 /dev/ttyS2。此前故障是 receive_s100p.py 与 uart_vps_receiver.py 竞争读取同一 UART，严禁再次同时运行。正式任务层后续切换为 uart_bridge_node.py + interboard.py 与 S100P cleaner-interboard；切换前先停止文本进程和所有 raw monitor，并确认每侧 UART 只有一个占用者。

不要重新安装或替换现有 SenseVoice、Qwen、cleaner-ai、wheeltec_robot、fwd_control 或已有 APP API。不要把建议 schema 误报为现成功能。不要通过编辑 ready/motion_authorized 字段绕过门禁。

请严格按本文阶段 0 到阶段 8 顺序推进：先冻结基线和恢复 Jetson SSH，再逐路验证四路相机实流；完成四路内参/畸变/外参和 S100P map 到 Jetson VRPN world 的坐标对齐；采集目标车数据并冻结 train/validation/test；完成二维障碍地图、覆盖路线和垃圾目标路线；再切换 CLNR 正式协议、实现 APP 网关和状态机；最后依次进行离线、架空、0.05 m/s 封闭场地、重规划、冷启动和 8 小时长稳测试。

每一步先做只读盘点和备份，然后直接实现、测试并生成机器可读证据。只有需要断电插线、摆标定板/地面点、架车、按硬急停或人工观察时才询问我。任何相机、位姿、地图、UART、路线 hash、近场安全或 ACK 门失败时都停止在当前阶段，不继续授权运动。

每次阶段汇报必须说明：改了什么、备份在哪里、运行了哪些真实命令、退出码和关键输出、还有哪些门未通过、是否可进入下一阶段、是否允许运动。默认不允许运动。
```

## 16. 必读证据和源文件索引

- 当前 UART 双读者根因和运动回归：`vision/evidence/jetson_uart_dual_reader_fix_and_motion_regression_2026-09-10.json`
- 相机角色和 bring-up：`vision/docs/CAMERA_RIG_EXEED_PRESET.md`
- HBN NV12 IPC：`vision/docs/HBN_CAPTURE_IPC.md`
- 内外参标定：`vision/docs/TARGET_CAMERA_CALIBRATION.md`
- 障碍足迹：`vision/docs/obstacle-footprint-mapping.md`
- 地图与路线预览：`vision/docs/map-route-api.md`
- S100P/Jetson 管脚和正式协议：`vision/docs/S100P_JETSON_ORIN_NANO_UART_INTEGRATION_REPORT.md`
- Jetson 文本联调接收器本地副本：`vision/integrations/jetson_ros1/uart_vps_receiver.py`
- 正式 S100P CLNR 实现：`vision/cleaner_vision/interboard_protocol.py`、`interboard_bridge.py`
- Jetson 覆盖路径候选：`incoming/cleaner-path-planning-jetson-s100p-v2.0.0/jetson_ros1/cleaner_coverage_bridge/`
- APP 现有合同：`H:\000s100p\01\docs\app-api.md`

