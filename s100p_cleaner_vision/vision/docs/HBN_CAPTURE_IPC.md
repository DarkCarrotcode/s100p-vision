# HBN 原生采集到 cleaner-vision 的帧接口

S100P 车载相机不枚举为通用 `/dev/video*` 时，由一个独立原生 helper 统一拥有
MAX96712、VIN、ISP/VPS 和 `hbn_vnode_getframe` 生命周期；Python `cleaner-vision`
不重复初始化解串器。IMX623 的 RAW12 必须先经过 ISP，ISX031 的 YUV422 经过 VIN/VPS，
两类输入最终都以 NV12 交给算法层。

helper 与 Python 之间使用 Unix stream socket。每条记录为：

```text
uint32_be header_bytes
UTF-8 JSON header（最多 4096 bytes）
NV12 payload（最多 32 MiB）
```

JSON 使用 `cleaner.hbn-nv12-frame/1.0`，字段集合严格固定：`role`、`channel_id`、
逐路严格递增的 `sequence`、`capture_monotonic_ns`、`timestamp_source`、
`hardware_synchronized`、`width/height`、`pixel_format=NV12`、`stride_y/stride_uv` 和
`payload_bytes`。任何未知字段、RAW/YUV 原始格式、奇数尺寸、非法 stride、长度不符、
超限或截断都拒绝。协议中没有地图写入或运动授权字段。

当前 `cleaner_vision.hbn_frame_ipc` 已实现有界增量解码、严格头校验、stride 去填充、
NV12→BGR 和到既有 `FramePacket` 的适配。操作者已在 2026-09-10 固定物理角色：
`J2100_A/704001945AA=front`、`J2100_B/702000865AA=front_left`、
`J2100_C/702000865AA=front_right`、`J2100_D/704001942AA=rear`。两只 865AA 必须由端口和耐久标签区分；D 路仍不得宣称已识别 Sensor 或已出流。
这只证明接线角色，不证明 profile、VC 或实流；Port A 上两套候选模式仍在下游 Sensor I2C
初始化阶段失败。成功点亮前禁止猜测 alias、reset/MFP 或 stream-on 表。

`native/hbn_frame_writer.[ch]` 是供未来 `hbn_vnode_getframe` helper 调用的无分配 C
封装器。它重新计算 NV12 长度、限制 token 字符、处理短写和 `EINTR`，不能携带地图或
运动字段；Unix socket 写入使用 `MSG_NOSIGNAL`，客户端断开不会以 SIGPIPE 杀死采集
进程。写入器可直接顺序发送 HBN 的 Y/UV 两个 plane，不先拼成临时大缓冲。
`native/hbn_vnode_frame_adapter.[ch]` 已对 RDK OS 4.0.5 的真实
`hbn_vnode_getframe`/`hbn_vnode_releaseframe` ABI 编译链接；它只接收已经建立并输出 NV12
的 vnode，不创建 camera/vflow。任何格式、长度或 socket 错误后都必须还帧一次，避免
耗尽 VIN buffer。`native/synthetic_hbn_producer.c` 与 `tools/verify_hbn_native_stream.py` 只用于
跨语言合同回归，不访问摄像头。

`native/synthetic_hbn_socket_server.c` 与 `tools/verify_hbn_native_socket.py` 进一步在板端
验证真实 AF_UNIX connect/accept/短读链路。测试 server 只绑定自动创建的临时新路径，
权限为 0600，拒绝覆盖已有文件，并在退出时删除自己创建的 socket。

`UnixHbnFrameSource` 连接专用 AF_UNIX stream socket，并在每个相机角色上强制序号和
单调时间戳严格递增。截断、重复、倒序或协议错误会关闭接收器且禁止复用。
`/run/cleaner-mcu/command.sock` 被显式拒绝，视觉帧与下位机高层命令不能混用。

`HbnSchedulerBridge` 要求三路角色与物理 `channel_id` 一一绑定，再复用已有调度器的每路
长度 1 最新帧槽。24 FPS 采集可覆盖旧帧，而不会形成推理积压；只有调度选中的帧才从
NV12 转 BGR，同一帧供障碍与垃圾模型时复用一次转换结果。真实角色现已绑定为
`j2100-b/front_left`、`j2100-a/front`、`j2100-c/front_right`，但链路、VC、HBN profile、
时间戳和出流状态仍保持未验证，不能据此启动采集。

实时障碍检测可以逐路异步消费以降低响应延迟；跨相机地图融合必须额外经过
`HbnFrameTripletAssembler`。它只接受 `vin_hardware` 纳秒时间戳，每路保持一个最新帧，
三路偏差不超过已验证上限才输出固定左/前/右顺序的三元组；超限时丢弃最老帧，不允许
堆积。软件上限固定为 20 ms，最终运行值应使用目标相机测试得到且不大于 20 ms 的值。

`HbnCameraTopology` 与 `config/installed_camera_extra_modes_20260910.json` 的 SHA-256
绑定，并分别设置“明确 supplier-profile probe”和“三路 capture”门禁。当前
`config/exeed_hbn_topology_TEMPLATE_NOT_VALIDATED.json` 只登记 Port A 已锁 GMSL2、识别
MAX96717F，因料号、Sensor/ISP、extra_mode 与 VC 未绑定，两个门禁都必须失败。

`cleaner-vision-hbn-preflight`（或 `python3 -m cleaner_vision.hbn_preflight`）是只读启动
门禁。`--check audit` 只证明 JSON、目录哈希和严格 schema 可读取，不授予采集资格；
`--check probe --port J2100_X` 要求该物理端口已绑定料号和供应商 profile；
`--check capture` 要求三路料号均非空、channel/角色/link/VC 唯一、稳定流和时间配对证据
全部齐全；左右两只相同的 702000865AA 是允许且预期的。
未通过时打印机器可读 JSON 并返回 2。`systemd/cleaner-vision-hbn-preflight.conf.example`
只是未来 HBN 服务的 drop-in 示例，当前不得安装到已验收的生产服务。
`cleaner-vision-hbn-capture-manifest` 只能从已经通过三路 capture 门禁的拓扑派生 native
helper 清单，并以新建、0600、拒绝覆盖的方式写出；当前未验证模板不会生成文件。这样
运维不能绕过物理收据，手工填写 sensor plugin、extra_mode、link 或 VC。

`config/exeed_camera_link_candidate_parameters_v1.json` 分开记录板端实测、芯片/扩展板官方
规格和用户提供但尚待供应商资料验证的模组参数。MAX96717F Rev.7 的固定链路是
3 Gbps 前向、187.5 Mbps 反向；当前 Port A 的 lock/DEV_ID 不能证明其后端是 IMX623 或
ISX031。D-Robotics 官方确认扩展板为 MAX96712、J2100 四路 GMSL2、每路最大
550 mA@12 V；总电流超过 700 mA 才要求接 J2001 外部 12 V，扩展板外部输入总上限
2.4 A。模组自己的 8--16 V、功耗、MCLK、100 nF 耦合等值尚未得到对应料号供应商表，
不能用于 I2C、PoC、reset/MFP 或 stream-on 写入。

时间戳策略：HBN `hbn_frame_info_t.timestamps` 在板内官方 Sunrise Camera 示例中按纳秒
使用，原生适配器因此只报告 `vin_hardware`。没有经过实测的 FSYNC 时必须保持
`hardware_synchronized=false`；只有三路硬同步验证通过后才可报告 `true`。即使为
`false`，也必须先证明三路时间戳属于共同 VIN 时间域，并测得不超过 20 ms 的配对偏差，
否则 capture 门禁失败。这只影响帧配对证据，不自动取得标定、地图或运动资格。

## HBN 目标域数据采集

`cleaner-vision-capture-hbn`（或 `python3 -m cleaner_vision.hbn_dataset_capture`）把通过
三路 capture 门禁的 HBN NV12 数据流转成可审计的目标域数据集。构造采集器时会重新加载
拓扑和相机模式目录并做一致性比较；若三路料号、角色、物理 link、VC、稳定流或时间配对
证据不完整，则在连接 socket 和创建输出目录之前返回失败。采集器也独立拒绝
`/run/cleaner-mcu/command.sock`，即使调用方注入了自定义数据源也不能混用视觉与控制通道。

默认每秒保存 2 组三相机画面，配置上限为 24 组/秒。每组先完成时间配对，再对左前、前、
右前三帧执行曝光、暗/亮像素比例、拉普拉斯清晰度和近重复检查；任一路不合格都会原子地
拒绝整组三帧，不允许形成相机数量不一致的数据。JPEG 先写临时文件再原子替换，最终
`bundles.jsonl` 记录逐帧 VIN 时间戳、序号、字节数和 SHA-256；`capture_report.json`
同时保存阈值、拒绝原因计数、重连计数、采样跳过数和配对偏差。若零组通过，只保留
`.partial/capture_failure.json` 供诊断，不生成可误用的完成数据集。
socket 断开时会先清除尚未凑齐的三元组并单独计数，禁止把断开前后的帧拼成同一组；
每路序号和时间戳单调性仍不重置，因此原生 helper 重启后若 lineage 回退会按失败关闭。

完成目录可继续交给既有 `cleaner-vision-finalize-target-capture`，按路线组而不是逐帧随机
划分 train/validation/test。`vin_hardware` 只证明记录了 VIN 硬件时间戳；只有拓扑中包含
独立的 FSYNC 实测收据时，报告才允许 `hardware_synchronized=true`。整条采集链固定为
`capture_data_only=true`，并保持定位、地图写入与运动授权为 `false`。

板内的 `tools/merge_vehicle_captures.py` 可把不同日期/路线固化后的清单合并，再由
`tools/plan_vehicle_capture_splits.py` 只依据元数据提出 capture-group 原子划分。合并会复制
并复核图像而不使用可被源目录静默改变的硬链接；复制之前统计所有源帧字节数，默认要求
完成后至少保留 2 GiB 空间，空间不足时不创建 staging 目录。划分结果仍是待人工确认的
proposal，冻结 test 后才允许仅对 train/validation 运行 HBM 预标注。

以下命令只能在实物拓扑已经通过 `--check capture` 且原生 helper 的专用视觉 socket
存在之后执行；当前未验证模板必须拒绝执行：

```bash
cleaner-vision-capture-hbn \
  --topology /etc/cleaner-vision/hbn_topology.json \
  --catalog /opt/cleaner-vision/current/config/installed_camera_extra_modes_20260910.json \
  --socket /run/cleaner-vision/hbn-frames.sock \
  --output /data/cleaner-vision/captures/route_001 \
  --duration-s 900 --sampling-hz 2
```
