# 当前部署盘点与磁盘迁移边界

## Windows H 盘（2026-09-08）

- 2026-09-08 最新只读盘点：已用 990,356,963,328 字节，可用 9,839,837,184 字节
  （约 9.16 GiB）。这包含新抽取的 MCubeS 24 帧审计子集；没有下载 9.96 GB 整包。
- `H:\00000shijue\data` 约 111.37 GiB。
- 最大目录包括 TACO 的两个近重复派生目录（各约 18.6 GiB）、roadwork
  约 16.85 GiB、LostAndFound 约 16.35 GiB。
- `H:\000s100p\01\downloads` 约 2.74 GiB；其中约 1.92 GB Qwen HBM 已部署到板端，
  但本地归档是否可删或迁移必须先校验板端副本哈希和板端可用空间。

## 板端连接状态

- 2026-09-08 Windows 未枚举交接中的 Remote NDIS“以太网 3”。
- `192.168.137.10` ping 和 TCP 22 均超时。
- COM6 名称存在且能只读打开；本次未向串口发送任何字节，未改变设备状态。
- 后续曾收到一次 `192.168.137.10` 的 ICMP 响应，但 `ipconfig /all` 仍无 RNDIS
  接口、本机无对应 ARP 项，SSH 和 8088 连接均被复位；同时主机存在 Clash Tunnel。
  因此该响应按代理/TUN 假阳性处理，不能据此声称板端已上线。

## D-Robotics 官方资料所能确认的边界

- S100/S600 的 camsys 支持最多 6 路相机；部分模块支持 V4L2，但官方说明默认启动是
  hbn 模式。MIPI 管线模式切换会卸载/加载多项内核模块，因此在确认真实接法和既有
  业务依赖前不执行切换。
  <https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/multimedia_development/S100/camsys>
- S100 4.0.5 下载页把“算法工具链/OE 开发包”和“大模型工具链”列为不同组件。
  这证明现有 LLM SDK 不能被当作视觉 HBM 编译环境；仍需在板端核对运行时版本，
  并在匹配的 OE 环境完成 ONNX→HBM。
  <https://developer.d-robotics.cc/rdk_s_doc/en/Quick_start/download?p=RDK+S100&v=4.0.5>
- 官方 USB 相机示例路径是
  `/app/pydev_demo/09_usb_camera_sample/usb_camera_snap.py`；FAQ 提醒 UVC 节点可能从
  `/dev/video8` 或更高编号开始，所以探针扫描全部 `/dev/video*`，不假定 video0。
  <https://developer.d-robotics.cc/rdk_s_doc/en/Basic_Application/Image/usb_camera>
  <https://developer.d-robotics.cc/rdk_s_doc/en/FAQ/interface>
- D457/335Lg 深度模组需要专门 V4L2 模块和适配 SDK。当前只确认到通用
  `VID_3277&PID_0051` 复合 UVC 设备，不能据此声称它是这些模组或具备公制深度。
  <https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/multimedia_development/multimedia_development/camera_bringup>

以上是官方能力范围，不是对当前板端实际安装状态的证明。板端实况必须由恢复连接后
的只读探针输出确认。

## 当前主机侧摄像头事实

- Windows 枚举到 `USB2.0 FHD UVC WebCam`（接口 `MI_00`）和
  `USB2.0 IR UVC WebCam`（接口 `MI_02`）。
- 两个接口共享父设备 `USB\\VID_3277&PID_0051\\200901010001`、相同物理位置，
  均使用系统 `usbvideo` 服务，因此是同一 USB 复合相机的 RGB/IR UVC 接口。
- 这不能证明设备输出公制深度，也不能证明 RGB/IR 硬件同步或存在可用标定。
- 相机当前枚举在 Windows；S100P 端是否可枚举仍需把相机接至板端后复核。
- OpenCV/DirectShow 会话探针能从索引 0、1 各抓取一帧，当前协商值均为 640×480；
  索引 0 为 YUY2，索引 1 为 NV12。OpenCV 索引不是稳定设备身份，不能写入产品配置。

## 迁移规则

1. 迁移前读取板端 `df -h`/`df -i`，确认目标路径处于预期 45 GiB 根分区且有足够余量。
2. 只迁移可重建的数据归档、模型和证据包；代码保留主机副本。
3. 每个大文件先在主机计算 SHA-256，复制到 `/opt/cleaner-vision/archive/` 或约定数据盘，
   板端复算一致后才允许移除主机源。
4. 优先迁移小而直接用于板端验证的模型/回放样本；不把 100 GiB 训练数据塞入 45 GiB
   根分区。
5. 删除主机源属于单独的破坏性步骤，只有用户明确批准具体清单后执行。

精确候选、哈希、板端目标路径和至少保留 15 GiB 板端空间的前置条件见
`HOST_TO_BOARD_MIGRATION_PLAN.json`。当前状态是 `planned_not_executed_board_unreachable`。
其中前置条件已拆成 `required` 与 `observed`，当前 SSH、板端空间、目标文件系统和
`cleaner-ai` 健康检查的观测状态均未满足或未知；不得把要求值 `true` 误读为已经验证。
