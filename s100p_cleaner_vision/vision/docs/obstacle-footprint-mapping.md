# 分割障碍轮廓到地图足迹

独立 cleaner-vision 的障碍角色不能只把 bbox 底边中心当成整个障碍物。对于宽车、路障、
行人或斜向护栏，这会严重低估横向占用范围。

当前实现保留 HBM YOLO-seg 的 polygon，并对轮廓沿图像 x 方向采样。每个采样列只取
最低交点，形成可能接触地面的下包络；不会把人体、车身等竖直掩码整体投影到路面。
随后依次执行：

1. 排除机盖、仪表台等自遮挡像素；
2. 使用已通过独立点验证的相机内外参和地面平面求交；
3. 使用相同 `capture_monotonic_ns` 在 PoseBuffer 中查找/插值车辆位姿；
4. 将多个接触点转换到 `map`；
5. 生成 `cleaner.vision-obstacle-footprints/1.0` sidecar，绑定 source、frame ID、
   frame seq、采集时间、track、类别、分数和模型 SHA-256；
6. 地图只增加这些端点附近的占用概率，不推断相机到障碍之间的自由空间。

`config/map_roles_runtime_multimodel_TEMPLATE_NOT_VALIDATED.json` 默认
`require_obstacle_footprints=true`。因此分割模型若没有 polygon、标定/位姿不同步、有效
接触点少于三个、置信度不足或 sidecar lineage 不一致，障碍不会写入地图。这个模板仍需
目标车标定和板端模型后才能使用，本身不是部署配置。

仅靠单目分割无法观测障碍背面、悬空物真实三维形状或低纹理区域；碰撞安全仍需要超声、
毫米波、激光雷达或已标定深度等独立近场传感器。这里完成的是保守的视觉占用证据，不是
安全认证。

动态足迹可选接入 `DynamicObstacleTracker`。它在已消除相机自运动的 map 坐标中，要求
相同外部 track 连续两次命中后才估速，拒绝超过配置物理速度的跳变，并生成默认 2 s、
0.25 s 步长的恒速预测点；不确定半径随预测时间增大、置信度按半衰期下降。每个新帧
会整体替换上一帧预测层，避免 15 FPS 重复累积成永久“幽灵墙”。不同外部 track 即使
空间接近也不合并。预测走廊只增加临时占用，绝不写自由空间或授权运动。

## 发布目标车标定

先使用主工程 `tools/calibrate_camera_ground.py` 从至少 8 个拟合点和至少 4 个独立验证点
生成不可覆盖 report/camera 文件。其输入必须显式含
`"evidence_scope":"target_vehicle"`。通过后再转换为 cleaner-vision 的严格协议：

```bash
PYTHONPATH=/opt/cleaner-vision/current python3 -m cleaner_vision.calibration_publish \
  --report /data/calibration/front_report_v1.json \
  --camera /data/calibration/front_camera_v1.json \
  --output /opt/cleaner-vision/config/front_ground_v1.json \
  --source-name front-camera-rigid-install-v1
```

发布器复核报告 schema、`qualified=true`、全部 checks、`target_vehicle` 证据范围、报告
SHA、camera 与报告参数一致性、完整外参以及逐验证点地面误差。输出不可覆盖；合成报告、
改动后的 report/camera、P95>0.15 m、最大误差>0.30 m 都会被拒绝。静态平面只适用于
标定平地；坡面运行仍要用同步深度/点云估计局部地面，不能沿用固定水平面。
