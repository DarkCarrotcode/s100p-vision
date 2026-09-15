# 目标三相机标定流程

## 状态边界

本流程已经实现为独立 `cleaner-vision` 工具，但当前没有目标车实流、标定图或地面控制点，
所以三路内参、畸变、外参和地图定位仍未完成。模板中的零值和 `synthetic` 明确不可部署，
不得改几个布尔字段后当作实车证据。

固定角色为：

| camera_id | 端口 | 零件号 | 方位 |
|---|---|---|---|
| `front` | J2100_A | 704001945AA | 正前 |
| `front_left` | J2100_B | 702000865AA | 左前 |
| `front_right` | J2100_C | 702000865AA | 右前 |

两只 865AA 必须依靠相机外壳和线缆两端的耐久标签区分。交换 B/C 后，原外参立即失效。

## 顺序

1. 每路先固定目标运行 profile、原生分辨率、裁剪、缩放和 ISP 设置。任何一项改变均需重标。
2. 每路独立采集至少 20 个覆盖全画面的标定板视角：至少 15 个只用于拟合，至少 5 个从不
   参与拟合、只用于独立验证。当前 `RectificationCalibration` 门要求拟合 RMS ≤1.0 px、
   验证 P95 ≤1.5 px、最大 ≤3.0 px，横纵覆盖均不少于 65%。
3. 生成并审核 `cleaner.camera-rectification/1.0` 后，所有地面控制点必须在**去畸变后的原生
   尺寸图像**上点选。不能在原始鱼眼图或 YOLO letterbox 图上点选。
4. 在平坦铺装区域布置实测地面点。`base_link` 约定 x 向前、y 向左、z 向上；每一点记录
   去畸变像素 `[u,v]` 和以米计的 `[x,y]`。
5. 拟合集与独立验证集不得使用相同物理点/像素对。默认至少 8 个拟合点、4 个验证点；建议
   实车使用 12–20 个拟合点和 8 个以上验证点，覆盖近、中、远与左右视野。
6. 每路分别运行板内工具。只有 `evidence_scope=target_vehicle` 且全部几何门通过时才创建
   `--camera-output`；失败仍保存报告，但不会发布可部署相机文件。
7. 再用 `cleaner-vision-publish-calibration` 把合格报告转换为定位器严格加载的
   `cleaner.camera-ground-calibration/1.0`。该发布器会复核报告 SHA、独立点误差与完整外参。
8. 最终还需以未参与拟合/验证的车辆行驶序列检查振动、滚动快门、位姿同步和 map 误差。
   PnP 合格不等于车辆运动已获授权。

## 输入格式

模板位于 `config/ground_control_calibration_input_TEMPLATE_NOT_TARGET_VEHICLE.json`，它故意因
占位 SHA 和空点集失败。实测文件必须使用协议
`cleaner.ground-control-calibration-input/1.1`，并只包含：

```json
{
  "schema": "cleaner.ground-control-calibration-input/1.1",
  "camera_id": "front",
  "evidence_scope": "target_vehicle",
  "rectification_calibration": "front_intrinsic_report_v1.rectification.json",
  "rectification_calibration_sha256": "REPLACE_WITH_64_LOWERCASE_HEX",
  "max_ground_range_m": 20.0,
  "excluded_image_polygons": [],
  "calibration_points": [
    {"point_id": "fit-01", "pixel_uv": [0.0, 0.0], "vehicle_xy_m": [2.0, -0.8]}
  ],
  "validation_points": [
    {"point_id": "val-01", "pixel_uv": [0.0, 0.0], "vehicle_xy_m": [2.5, 0.3]}
  ]
}
```

示例中的 SHA 与 `pixel_uv` 为占位值，不能运行。外参工具不再接受手填 `fx/fy/cx/cy`；
它必须加载已合格的 `.rectification.json`，复算 SHA，并从其中取得去畸变后的尺寸和相机
矩阵。文件里的 `camera_id` 还必须与地面点输入一致，避免把两只相同 865AA 的标定串用。
相对路径以地面点 JSON 所在目录为基准，也可以填写板内绝对路径。

## 内参与去畸变命令

为每一路建立两个完全分开的目录；同一张图不能出现在两个目录，文件名也不能重复。工具会
按文件名排序，复算每张图片 SHA-256；即使同一图片改名，内容哈希重复仍会被拒绝。它要求
全部图片具有相同原生分辨率，并使用
`findChessboardCornersSB` 检测角点。`--board-columns/--board-rows` 指黑白棋盘的**内角点**
数量，不是方格数量；`--square-size-m` 是实测方格边长。

```bash
cd /opt/cleaner-vision/releases/20260909_vision_022
PYTHONPATH=. python3 -m cleaner_vision.intrinsic_calibration \
  --calibration-dir /data/cleaner-vision/calibration/front/checkerboard_fit \
  --validation-dir /data/cleaner-vision/calibration/front/checkerboard_validation \
  --output /data/cleaner-vision/calibration/front/intrinsic_report_v1.json \
  --camera-id front \
  --lens-model opencv_fisheye \
  --board-columns 9 --board-rows 6 --square-size-m 0.030 \
  --evidence-scope target_vehicle --reviewer operator_name
```

镜头是否采用 `opencv_fisheye` 必须按实际投影模型与独立验证误差选择；不能因为“看起来广角”
就固定。普通径向/切向模型使用 `brown_conrady`。输出报告不可覆盖，记录未检测到棋盘的图、
数据集身份、训练 RMS、逐验证视角误差和覆盖门。只有全部门通过时才额外创建同名
`.rectification.json`，该文件可直接由 `RectificationCalibration` 和 `FrameRectifier` 加载。
合成数据或缺少复核人时，即使数值拟合良好也不会发布可部署文件。

## 地面外参板内命令

```bash
cd /opt/cleaner-vision/releases/20260909_vision_022
PYTHONPATH=. python3 -m cleaner_vision.ground_extrinsics_calibration \
  --input /data/cleaner-vision/calibration/front_ground_points_v1.json \
  --report /data/cleaner-vision/calibration/front_ground_report_v1.json \
  --camera-output /data/cleaner-vision/calibration/front_camera_extrinsics_v1.json
```

输出路径不可覆盖。报告包含 RANSAC 内点/离群点、校准与独立验证逐点误差、图像/地面覆盖、
相机高度、完整 3×3 `camera→base_link` 旋转和平移。报告始终固定
`map_write_allowed=false`、`motion_authorized=false`；只有后续定位和整车门禁才能改变运行状态。
