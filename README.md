# Cotton Tracking

面向移动农业机器人的棉田语义点检测与持续跟踪。系统使用
`Real-Time-Crop-Recognition-and-Stem-Localization` 的 TensorFlow `stem`
输出提取植株中心，再把中心点动态加入 causal BootsTAPIR。即使检测器在后续帧
暂时没有响应，TAP 仍可维持对应点的轨迹。

```text
ROS bag RGB
    │
    ▼
中心方形裁剪（256×256）
    │
    ▼
stem 热图 ── 阈值/连通域/近邻合并 ──► 语义中心点
                                         │
                                         ▼
                           causal BootsTAPIR 动态轨迹池
                                         │
                                         ▼
                         坐标、可见性、持久 ID、可视化视频
```

## 当前数据结果

测试数据：
`20260626_173018.bag`，499 帧，约 29.92 FPS。

- 中心检测器输出 300 次观测，在 39.1% 的帧有检测结果。
- TAP 将“至少存在一条可见语义轨迹”的覆盖率提高到 90.4%。
- 共建立 104 条轨迹，196 次检测被关联回已有轨迹，没有轨迹槽位溢出。
- 单条轨迹可见时长中位数 14 帧，最长 53 帧。
- RTX 4090 上，中心检测约 57.4 FPS；TAP 跟踪加视频渲染约 19.1 FPS。

![Full sequence contact sheet](results/cotton_20260626/contact_sheet.jpg)

详细统计位于
[`results/cotton_20260626`](results/cotton_20260626)。

## 代码布局与外部依赖

仓库已经包含本项目使用的全部源码：

- `tools/`：ROS bag 导出、语义中心导出和在线 TAP 跟踪主程序。
- `tools/estimate_background_motion.py`：静态背景 RANSAC 相机运动估计。
- `tools/predict_leaf_motion.py`：相机补偿后的 Kalman/周期混合预测。
- `tools/evaluate_center_predictions.py`：人工中心点真值精度评测。
- `experiments/`：固定点、动态角点管理和 detector checkpoint 探测程序。
- `third_party/tapnet/`：完整 TAPNet/BootsTAPIR 源码、配置、Colab 和许可证。
- `third_party/stem_localization/`：杂草/植株中心项目的训练、测试和模型源码，
  包括当前机器上的本地修改。

第三方源码版本见 [`SOURCE_VERSIONS.md`](SOURCE_VERSIONS.md)。

由于 GitHub 普通 Git 单文件上限为 100 MB，本仓库不分发 bag、数据集、生成
视频和模型权重。运行前仍需准备：

1. ROS Noetic，以及 `rosbag`、`cv_bridge`。
2. stem detector 的 `modelstem3` 权重目录。
3. causal BootsTAPIR 权重 `causal_bootstapir_checkpoint.pt`。

本次验证使用两个独立 Conda 环境：

- `ZYS`：Python 3.9、TensorFlow 2.14。
- `TAP`：Python 3.12、PyTorch 2.5.1、CUDA 12.1。

依赖清单分别见
[`requirements-detector.txt`](requirements-detector.txt) 和
[`requirements-tap.txt`](requirements-tap.txt)。GPU 版 PyTorch 请按本机
CUDA 驱动安装，随后执行：

```bash
conda run -n TAP pip install -e third_party/tapnet
```

## 运行

### 1. 从 ROS bag 导出图像

```bash
source /opt/ros/noetic/setup.bash
/usr/bin/python3 tools/extract_rosbag_frames.py \
  --bag /path/to/input.bag \
  --topic /device_0/sensor_1/Color_0/image/data \
  --output-dir output/sequence
```

输出 `frames_center_crop_256.npy` 和 `timestamps.npy`。
这里显式使用 Ubuntu/ROS Noetic 的系统 Python，避免激活 Conda 后调用到与
ROS Python 包不兼容的解释器。

### 2. 提取植株中心

```bash
conda run -n ZYS python tools/export_stem_detections.py \
  --frames output/sequence/frames_center_crop_256.npy \
  --model-dir /path/to/modelstem3 \
  --output-dir output/sequence/stem_detector \
  --threshold 0.78 \
  --merge-radius 16
```

检测器的原始网络输入是固定的 `5×300×400×3`。程序会自动批处理、恢复
TensorFlow 图、输出中心点 JSON，并将中心坐标映射回 TAP 的 256×256 图像。

### 3. 用 TAP 持续跟踪

```bash
conda run -n TAP python tools/run_stem_tap_tracking.py \
  --frames output/sequence/frames_center_crop_256.npy \
  --timestamps output/sequence/timestamps.npy \
  --detections output/sequence/stem_detector/stem_detections.json \
  --checkpoint /path/to/causal_bootstapir_checkpoint.pt \
  --output-dir output/sequence/stem_tap \
  --slots 32 \
  --duplicate-radius 16 \
  --max-invisible 5
```

可视化视频中：

- 红圈：当前帧检测器直接输出的中心。
- 彩色点和尾迹：TAP 跟踪结果。
- 数字：跨帧保持的轨迹 ID。

`stem_tap_tracks.npz` 包含：

- `tracks`：形状为 `(frame, slot, 2)` 的 `(x, y)` 坐标。
- `visibles`：TAP 可见性。
- `track_ids`：持久语义轨迹 ID。
- `active_counts`、`new_track_counts` 和 `timestamps`。

### 4. 用静态背景点估计机器人相机运动

这里假设环境背景不动、机器人相机在移动。输入为
`experiments/run_tap_dynamic.py` 产生的非语义背景轨迹：

```bash
conda run -n TAP python tools/estimate_background_motion.py \
  --background-tracks output/sequence/background/tap_dynamic_tracks.npz \
  --output-dir output/sequence/background_motion \
  --model affine \
  --ransac-threshold 2.5 \
  --minimum-points 8
```

程序使用相邻帧中相同的背景轨迹 ID 建立对应点，通过 RANSAC 去除可能摆动的
叶片点和错误匹配。默认使用 partial affine；homography 虽然离线重投影误差
略低，但在线外推透视参数更容易放大误差。

### 5. 预测背景补偿后的摆动

```bash
conda run -n TAP python tools/predict_leaf_motion.py \
  --semantic-tracks output/sequence/stem_tap/stem_tap_tracks.npz \
  --background-motion output/sequence/background_motion/background_motion.npz \
  --output-dir output/sequence/leaf_predictions \
  --horizons 1,3,5,10 \
  --history-window 30 \
  --camera-window 3
```

输出同时包含：

- `online_background`：只按历史相机运动外推，不预测叶片相对运动。
- `online_kalman`：相机补偿后使用常速度 Kalman。
- `online_hybrid`：Kalman 与自动频率搜索的周期模型按拟合置信度融合。
- `oracle_camera_*`：使用真实后续背景变换的离线诊断，仅用于分离相机外推误差，
  不能作为在线结果。

### 6. 使用人工中心点真值评测

```bash
conda run -n TAP python tools/evaluate_center_predictions.py \
  --predictions output/sequence/leaf_predictions/leaf_predictions.npz \
  --ground-truth annotations/your_centers.csv \
  --output-dir output/sequence/metrics \
  --match-mode auto \
  --maximum-match-distance 50 \
  --pck-thresholds 5,10,20
```

支持 CSV、JSON、YOLO 标签目录，以及语义轨迹 NPZ。标注格式说明见
[`annotations/README.md`](annotations/README.md)。有持久目标 ID 时可直接
按 ID 评测；只有逐帧中心点时使用匈牙利匹配。输出包括平均/中位/P90 像素
误差、RMSE、PCK@5/10/20、匹配 precision 和 recall。

## 当前摆动预测回测

下面结果使用 TAP 的未来跟踪位置作伪真值，只能验证算法链路和比较模型，不能
替代人工标注精度：

| 预测长度 | Online background | Online hybrid | Oracle-camera hybrid |
| ---: | ---: | ---: | ---: |
| 1 帧 | 1.42 px | 1.36 px | 1.34 px |
| 3 帧 | 3.80 px | 2.59 px | 2.48 px |
| 5 帧 | 5.86 px | 3.85 px | 3.65 px |
| 10 帧 | 9.65 px | 6.53 px | 5.98 px |

背景 affine RANSAC 在 498 个帧间变换上全部成功，中位内点率 97.9%，中位
背景重投影误差 0.50 px。完整指标见
[`results/cotton_20260626`](results/cotton_20260626)。

下图中绿色圆点为未来 TAP 位置，紫色叉为提前 5 帧的在线预测，黄线为误差：

![Five-frame prediction backtest](results/cotton_20260626/prediction_h5_contact_sheet.jpg)

## 方法边界

相机运动已经通过静态背景点从叶片轨迹中分离。在线预测仍需外推机器人未来
运动，因此机器人突然转向或速度突变时会产生离群误差；`oracle_camera` 指标
可以量化其中有多少来自相机外推。若后续接入 YOSO-SLAM 的未来短时位姿估计，
可直接替换在线相机变换预测，而不需要修改叶片摆动模型。
