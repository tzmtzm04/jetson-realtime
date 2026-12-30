# 双目人体姿态 0.9

这是 1.0 二进制包对应的未编译源码。输入是一路左右并排的 MJPEG，输出左右眼 17 点和三角化后的三维点。

相较于之前的版本，这一版流程更快、更准。实时姿态大约 59 fps，接近相机的 60 fps。在没有牺牲精度的前提下优化了计算速度。

平台是 Jetson。默认相机格式是 `3840×1080`、约 60 fps 的并排 MJPEG。姿态网络是 YOLO26n-pose，TensorRT FP16，输入 640×640。

## 目录

| 路径 | 内容 |
|---|---|
| `capture/` `pipeline/` `native/` | 采集、前处理、推理、显示 |
| `models/yolo26n-pose_fp16_b2.trt` | 本机已编好的 batch=2 引擎 |
| `models/yolo26n-pose_b2.onnx` | 重建引擎用 |
| `calib/stereo_sbs.json` | 当前这台相机的双目标定。换相机要重标 |
| `scripts/run_full_flow.py` | 全流程 |
| `scripts/run_capture_flow.py` | 只跑到左右眼 640 RGB |

引擎跟 GPU 架构和 TensorRT 版本绑定。换机器后用 `scripts/build_engine.sh` 重建。

二进制交付：

```bash
bash scripts/pack_binary.sh
```

这会把 `capture`、`pipeline` 编成 Nuitka `.so`，写到并列的 `jetson_realtime_1.0`。

## 构建

需要本机已安装 Jetson Multimedia API、CUDA、TensorRT、GStreamer、OpenCV、NumPy。

```bash
make
```

## 运行

旋转是可选的：

- `none`：横装，不转
- `cw90`：左相机在上，右相机在下
- `ccw90`：右相机在上，左相机在下

实时相机：

```bash
export DISPLAY=:0
python3 scripts/run_full_flow.py --device /dev/video0 --rotate none --show --seconds 60
```

回放一段 MJPEG：

```bash
python3 scripts/run_full_flow.py --mjpeg /path/to/session.mjpeg --rotate none
```

只看前处理：

```bash
python3 scripts/run_capture_flow.py --mjpeg /path/to/session.mjpeg --rotate none --index 0 30 120
```

默认引擎是 `models/yolo26n-pose_fp16_b2.trt`，默认标定是 `calib/stereo_sbs.json`。可以用 `--engine`、`--calib` 换掉。

## 重建引擎

```bash
bash scripts/build_engine.sh
```

这会用目录里的 `models/yolo26n-pose_b2.onnx` 生成 `models/yolo26n-pose_fp16_b2.trt`。

## 引用

作者计划在 2027 年发表论文，并继续优化这条流程。预印本出来之前，请引用本仓库（`CITATION.cff`）。

## 致谢

见 `NOTICE`。简要包括：Ultralytics YOLO26-pose 与 LetterBox 几何、OpenCV、NVIDIA TensorRT / VIC / NVJPG、Pose2Sim 的标定与三角化实践、One Euro Filter、COCO-17。

## 许可

Apache-2.0。第三方说明见 `NOTICE`。
