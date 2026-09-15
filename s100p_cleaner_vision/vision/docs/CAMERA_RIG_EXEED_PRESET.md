# EXEED 三相机预设与标定门禁

日期：2026-09-10

## 当前结论

目标拓扑按四路冻结为：`J2100_A / 704001945AA = 正前`、
`J2100_B / 702000865AA = 左前`、`J2100_C / 702000865AA = 右前`、
`J2100_D / 704001942AA = 车尾`。D 路的 Sensor、supplier profile、VC 和实流仍未验证。
A 的端口、料号和方位由操作者明确确认；B/C 是操作者授权后由视觉集成侧选定的逻辑左右
分配。两只 865AA 必须在外壳和线束上分别贴耐久左/右标签，维修或重新插线后复核。
机器可读预设位于
`config/exeed_three_camera_rig_ROLE_BOUND_NOT_STREAM_VALIDATED_20260910.json`；角色已完整，
但 `capture_ready=false`、`runtime_ready=false`，不能被误当成已打通相机。

操作者已确认 D2000 绿色常亮且 J2001 已接外部 12 V。2026-09-09 以不匹配的官方
`ar0820std-1080p30` 配置测试时，A/B/C/D 都未锁链；这条记录只否定 AR0820 配置，不能再
作为“实际相机没有 GMSL 链路”的结论。2026-09-10 使用板内 `hobot-camera` 4.0.5 自带的
ISX031/IMX623 插件后，J2100 Port A 已在 MAX96712 上锁定，并能访问串行器别名。只读
`DEV_ID(0x000D)=0xC8`、`DEV_REV(0x000E)=0x06`；Analog Devices 官方 MAX96717F 数据手册
将 `0xC8` 明确定义为 MAX96717F。因此 Port A 已确认：12 V PoC 条件存在、GMSL2 链路可锁、
串行器为 MAX96717F Rev 6。Port A 随后被确认是正前 `704001945AA`；内部 Sensor/ISP
仍未通过读回或实流确认，ISX031 目前只是与用户料号信息相符的候选。

ISX031 候选 `BLDCAS_M25F198D4P1A1_S2R0T8E5` 可完成解串、串行器配置和 Sensor attach，
插件报告候选输出为 1920×1536@30、YUV422/DT `0x1E`；但启动流时向 Sensor 别名
`0x1B` 写 `0x8A01` 返回 I/O 错误。诊断窗口内 MAX96717F 的地址翻译寄存器为
`0x44=0x36`、`0x45=0x34`，即 `0x1B → 0x1A` 已正确设置，而下游 `0x1A` 不应答。
这可能是 Sensor/ISP 地址、复位 MFP、供应商变体或实际模组型号不匹配，不能把插件的
“init done”误报成 ISX031 已识别或已出流。

板内还存在 LCE IMX623 FOV100 官方调优预设（1920×1536、RAW12/DT `0x2C`、30 FPS、
PWL mode 5、extra mode 2、config index `0x4000`）。使用该原厂插件时 Port A 同样能锁链并
初始化 MAX96717F，但 Sensor 初始化在寄存器 `0x9C0C` 访问处失败；独立 sample 包装探测
也在 Sensor attach 前返回 `HBN_STATUS_CAM_SENSOR_OP_ERROR`。所以 Port A 目前不能在
IMX623 与 ISX031 之间定型。最新证据见
`evidence/exeed_gmsl_camera_bringup_20260910.json`。

已通过**纯静态 ELF 解析**确认板内插件的 `extra_mode` 表，而不是继续对带电硬件轮询模式：
`isx031std` 含 13 个有效模式（0–12），其中 BLDCAS M25 FOV198 是 12；`imx623std` 含
8 个有效模式（0–7），其中 LCE GM24 FOV100/S2T8 是 2。静态表与先前两个探测编号一致，
因此已发生的 Sensor 访问失败不能归因于 `extra_mode` 整数误猜。完整清单位于
`config/installed_camera_extra_modes_20260910.json`。该清单只证明“当前 4.0.5 插件编译支持
这些供应商变体”，不证明 Port A 或三只 EXEED 实物属于其中任一变体；在获得端口—料号收据、
供应商/EEPROM 证据、Sensor/ISP 地址及复位/FSYNC MFP 前，禁止用 0–12/0–7 轮询硬件来碰运气。

| 插件 | `extra_mode` | 板载模式名 | 状态 |
|---|---:|---|---|
| ISX031 | 0–5 | HIKVISION/SENSING/WHETRON 变体 | 仅插件静态目录 |
| ISX031 | 6–12 | LCE/STARFISH/LONGHORN/BRANDY/LC032/SHINE/BLDCAS | 仅插件静态目录；12 已探测但未出流 |
| IMX623 | 0–7 | LCE FOV100/60、HORN FOV200、LIAUTO FOV200 | 仅插件静态目录；2 已探测但未出流 |

| 零件号 | 当前方位 | 证据状态 | 还缺什么 |
|---|---|---|---|
| 702000865AA（实例 1） | 左前 / J2100_B | 操作者授权的逻辑分配 | B 端锁链、IMX623 身份、原生模式、实流、内外参 |
| 704001945AA | 正前 / J2100_A | 操作者明确确认；A 已锁链并识别 MAX96717F | ISX031 身份、正确 emode、实流、内外参 |
| 702000865AA（实例 2） | 右前 / J2100_C | 操作者授权的逻辑分配 | C 端锁链、IMX623 身份、原生模式、实流、内外参 |

车规同轴接头的外形本身仍不能证明协议；本次 Port A 的锁链与 `DEV_ID=0xC8` 才构成
GMSL2/MAX96717F 的实测证据。其他端口和其他相机不能由 Port A 外推。D-Robotics 官方
S100 相机扩展板采用 MAX96712，提供最多四路 GMSL2 和 12 V PoC；新传感器 bring-up 仍
需要确切 Sensor/ISP、供应商 extra mode、复位/同步 MFP、输出格式和初始化资料。`942AA`
不属于当前三相机组合。禁止带电
插拔，也禁止为“试一下”盲写未知寄存器。

## 已收到的接口参数：如何使用

以下信息作为供应商候选基线，不等同于三只实物均已验证：

完整机器可读候选表位于
`config/exeed_camera_supplier_interface_candidates_v1.json`；它与运行 rig 模板分离，固定
`runtime_ready=false`，不会因为收到一组典型参数就越过实流和标定门禁。

| 层级 | 候选参数 | 当前实测约束 |
|---|---|---|
| 模组外部 | 50 Ω 同轴、FAKRA/HFM、PoC 8–16 V（典型 12 V） | Port A 在现有 12 V 条件下锁链；未测每只模组实际阻抗、电流或接头编码 |
| 串行链路 | GMSL2、MAX96717/MAX9295A 候选 | Port A 已通过只读 ID 确认为 MAX96717F Rev 6 |
| IMX623 | RAW10/RAW12，2/4 Lane，24/27 MHz 候选 | 板内 LCE 预设是 RAW12 1920×1536@30；Sensor 尚未应答完成 |
| ISX031 | YUV422/RGB888，2/4 Lane 候选 | BLDCAS 插件报告 YUV422 1920×1536@30；尚未出流 |
| S100P 侧 | MAX96712 → RX4、I2C3、4-Lane D-PHY | RX4/I2C3/MAX96712 已实测进入初始化；VC 路由仍按端口动态配置 |
| 同步 | MAX96712 广播触发、Serializer MFP → FSYNC/XTRIG | 尚未确认模组 MFP 线位，禁止宣称硬同步已实现 |

需修正一个单位：MAX96717F 官方规格是 **3 Gbps 前向、187.5 Mbps 反向**，不是
187.5 kbps；MAX96717（非 F）可支持 3/6 Gbps，而当前 Port A 的 `DEV_ID=0xC8` 对应
MAX96717F，不能按 6.24 Gbps 预设。3/6 Gbps 与部分资料写的 3.12/6.24 Gbps 是不同
统计口径，驱动配置应使用芯片/SDK 定义值，不能直接混填。

还需修正“交流耦合电容串联在差分线路上”的表述：此处是 GMSL2 **单端同轴**链路，
信号与 PoC 直流经 Bias-Tee/滤波网络共缆；器件值、耐压、布置及是否需要额外串联电容必须
服从摄像头、MAX96712 扩展板和线束的原理图/BOM，不能把通用的 100 nF 差分链路做法直接
外推到现有成品板。FAKRA/HFM 的颜色和机械键位也只能辅助识别，不能单独证明阻抗、协议或
PoC 电气额定值。

现在不应先写一份“通用 DTS 模板”并刷入。当前设备树已经提供 I2C3、MAX96712 和 RX4，
且原厂 HBN 相机栈能完成 Port A 锁链；阻塞点位于模组专属初始化/复位，而非缺少一个通用
DTS 节点。端口—料号—角色映射现已完整；下一步先用单一、明确的供应商 profile 让每路
稳定出流，再决定是否需要
DTS 固化 VC/endpoint；任何 DTS 变更都应保留回滚并单独验收，当前没有执行。

2026-09-10 对**运行中的**设备树再次只读核对：`/soc/vcon@4/status="okay"`、`bus=3`、
`rx_phy=<1 4>`（D-PHY/RX4）、`poc_map=0x1320`。这与两份隔离 HBN profile 的 I2C3/RX4
选择一致。`/boot/overlays` 下存在某个 `.dtso` 文本只表示文件已安装，不能替代运行树；
判断当前路由以 `/sys/firmware/devicetree/base` 为准。对应证据为
`evidence/camera_live_route_probe_20260910.json`。目前不新增、不刷入 DTS 模板。

2026-09-10 进一步核对 D-Robotics 官方 `hobot_mipi_cam` develop 分支提交
`3583aa0e250fff46bf3236d691bb72c12d4f857b`。该版本已经包含 S100 的
`gmsl_isx031std_1deserial_2link_config.json`，其 MAX96712 双路示例使用物理 link 0 与 3、
共同进入 MIPI RX4；源码按 pipeline 创建顺序分配 VC0 与 VC1。因此必须把“J2100 物理
link”和“CSI-2 VC”作为两个字段：A/B/C/D 固定对应 link 0/1/2/3，VC 则需由最终配置与
实流证据确认，不能简单令 `VC=link`。拓扑加载器现已拒绝 J2100 端口与物理 link 不一致，
但只要求 VC 唯一，不强制二者相等。

这份上游示例的 link descriptor 是 `isx031std:14@512`，而板内 4.0.5 插件静态表把操作者
报告的 BLDCAS M25 变体列为 `extra_mode=12`。二者是供应商 profile 差异，不是可以互换的
数字。官方源码已只作为 5.9 MiB 的参考副本保存到
`/opt/cleaner-vision/sources/hobot_mipi_cam`，没有安装、没有启动。由于当前板载 ISX031
插件没有 mode 14，不会用该 mode 探测硬件。电脑上的一次性浅克隆已经在板端提交号与关键配置哈希校验
后删除。

官方参考：

- D-Robotics S100 Camera Expansion Board：
  https://developer.d-robotics.cc/rdk_doc/en/rdk_s/Quick_start/hardware_introduction/rdk_s100_camera_expansion_board/
- D-Robotics Camera Bring-up：
  https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/multimedia_development/multimedia_development/camera_bringup
- D-Robotics S100 Camera Bring-up：
  https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/multimedia_development/S100/camera_bringup
- D-Robotics S100 camsys：
  https://developer.d-robotics.cc/rdk_s_doc/en/Advanced_development/multimedia_development/S100/camsys

## 图像处理顺序

每一路严格执行：

1. 读取原生帧和采集侧单调时间戳，保留 camera/channel ID。
2. 用该物理相机、该原生分辨率专属的内参和畸变模型生成 remap 表；映射只生成一次。
3. 对原生帧去畸变/校正，输出固定针孔图。输入分辨率不一致立即失败，不自动缩放冒充。
4. 在校正图上按长宽比 letterbox 到检测器输入，不做拉伸。目前预设提供
   `balanced_640=640×640` 和 `quality_960=960×960`，填充值 BGR `(127,127,127)`；
   640 是首个板端 profile，960 仅在同一 S100P+Qwen A–E 资源矩阵中保留为候选。
5. 每路独立检测/分割。感知路径不拼接全景图，以免在接缝处引入框、mask 和尺度畸变。
6. 只有该路内参、`camera_optical_frame→base_link` 外参、采集时间和位姿全部合格，才把
   观测投影到车体/地图并做跨相机去重。全景拼接若需要，只作为 APP 预览旁路。

运行代码 `cleaner_vision.camera_rectification` 支持 OpenCV Brown-Conrady 和 fisheye
两种模型，加载时强制检查图像尺寸、矩阵、系数数量、独立验证视图、覆盖度、RMS/P95/max
重投影误差和人工签核；`FrameRectifier` 使用一次预计算的定点 remap 表。现阶段未获得
真实标定图，故没有填入任何虚假内参或畸变系数。

OpenCV 官方建议标定后用 `initUndistortRectifyMap`/fisheye 对应函数预计算映射，再逐帧
`remap`：https://docs.opencv.org/5.0/tutorials/calib3d/camera_calibration/camera_calibration.html

## 四路组合与算力策略

- 正前路负责行驶走廊和最远制动相关障碍，最终实车模式中不能因垃圾精修降级安全证据。
- 左前/右前路负责侧前盲区、转向扫掠区和近场垃圾补充；现分别绑定 J2100_B/C。两只
  865AA 同料号，故调度器按端口/通道 ID 区分，不能只按 part number 区分。
- 三路都采用长度 1 的最新帧槽，拥塞时丢旧帧；禁止排队形成过时障碍结果。
- 640/960、各路 FPS、是否交替侧路，只能由真实 HBM、真实三路解串、Qwen/SenseVoice 并发、
  DDR/ION/BPU/CPU/温度/功耗和高速制动证据决定。当前不冻结“高速模式”的相机帧率。

## 到板后的核验顺序

1. 断电记录每只相机正反面、镜头、连接器键位/颜色、线束和全部刻字；固定
   `part_number→physical_mount→channel` 收据。
2. 获取或实测确认 Sensor、Serializer、链路协议、电压/PoC 和最大电流；与扩展板兼容性
   书面核对。若三路总功耗超过扩展板文档条件，使用规定的外部 12 V 供电。
3. 逐路 bring-up，再三路并发；保存 media graph/hbn 或 V4L2 身份、原生宽高、FPS、像素
   格式、时间戳来源、掉帧和错误计数。S100 默认采集方式可能是 hbn，不能假定 `/dev/video0`。
   `cleaner-vision-probe --pretty` 会只读采集逐节点 topology/capability、I²C/驱动、内核
   相机模块、设备树、HBN/VIO 组件、系统版本和资源余量，作为下载/安装决策的前置证据。
   若实际驱动稳定暴露三路 V4L2 节点，可将这些实测值写入一份新的核验配置，并用
   `cleaner-vision-capture-v4l2` 有界采集。该工具只在三路方位、链路和实流资格全部为真、
   节点均位于 `/dev` 且不重复时启动；以每路 `read()` 完成单调时间作软件配对，超过配置
   skew 就丢旧帧。结果保存逐图哈希、配置快照和清单哈希，但固定禁止定位、地图写入和运动。
   若实际走 hbn/camsys 而非 V4L2，应实现同一 `FramePacket` 边界的 hbn 采集后端，不能为
   迁就现有入口切换内核模块或伪造 `/dev/video*`。
   采集结束且操作者补录 session、route、真实天气/路面条件后，再运行
   `cleaner-vision-finalize-capture`。转换器会复核配置/清单/逐图哈希、每路序号与时间、
   三路 skew，并输出已有训练工具使用的 `sanitation-target-capture/1`。整次同步录制固定为
   一个 `capture_group`，左右/正前仅写入 `physical_camera_role`，从根上禁止同一时间邻近帧
   被拆到不同 train/val/test。生成时保持 `unassigned`，测试集只能在完整 group 层冻结。
4. 每只相机独立采集不少于 15 个覆盖全画面的标定视角，另留不少于 5 个独立验证视角；
   Brown 和 fisheye 都拟合并根据真实残差及保留视场选择，不根据“周视”字样先验硬选。
5. 在最终安装位姿、最终校正分辨率上进行地面控制点外参标定；复用现有
   `tools/calibrate_camera_ground.py` 和 cleaner 发布门禁。
6. 用同一静态目标跨三路验证时间配对、车体系落点和重复观测合并；再跑垃圾、障碍、地图、
   路径与 Qwen 并发 A–E。任何一层未通过时只发布带 camera ID 的图像框，地图位置无效。

连接恢复后，板端若缺视觉必需依赖，可在不替换现有 SenseVoice/Qwen/APP API/Agent/下位机
环境的前提下补齐：先锁定系统、架构、SDK/runtime 版本和磁盘余量，只采用相容的官方包，
下载后记录来源、版本与 SHA-256，并在隔离环境/独立 cleaner-vision 服务内安装和回归。

## 尚未实现/尚未证明

- 仅 Port A 已证明 GMSL2 链路和 MAX96717F，并已绑定正前 945AA；内部 Sensor/ISP 仍未
  证明，B/C 的链路状态也不能由 A 外推。
- 三路角色映射已固定，但两只 865AA 的左右身份依赖外壳与线束标签，尚未完成实车安装核验。
- 未采集真实帧，未生成真实内参、畸变、外参或三路同步证据。
- 已恢复板载插件的全部 `extra_mode` 静态清单；945AA→ISX031、865AA→IMX623 仍是供应商
  候选关联，不是 Sensor 读回。只允许每端口一个明确 profile 的有界探测，不进行模式遍历。
- AR0820C 配置四路未锁是历史负向对照；正确插件下 Port A 已锁，但 IMX623 与 ISX031
  两个候选都未完成 Sensor 出流。
- 已实现独立的三路 V4L2 目标数据采集入口和严格配对/审计核心，但目标相机尚未出流，
  因此没有真实采集结果，也未接入常驻 cleaner-vision/ROS 2。
- 未在 S100P 上测三路 640/960 与现有 Qwen/SenseVoice 并发，不能宣称实时或允许运动。
