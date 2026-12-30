# jetson-realtime

私有仓库。这里放同一版双目人体姿态流程的两份交付：

| 目录 | 内容 |
|---|---|
| `jetson_realtime_0.9` | 未编译源码 |
| `jetson_realtime_1.0` | Nuitka 二进制，可单独运行 |

相较于之前的版本，这一版流程更快、更准。

实时姿态大约 59 fps，接近相机的 60 fps。在没有牺牲精度的前提下优化了计算速度。

作者计划在 2027 年发表论文，并继续优化这条流程。预印本出来之前，请引用本仓库（`CITATION.cff`）。

包里没有采集录像或实验片段。运行需要的引擎和标定已经放在各自目录里。

## 运行 1.0

```bash
cd jetson_realtime_1.0
python3 scripts/run_full_flow.py --mjpeg /path/to/session.mjpeg --rotate none
```

实时相机：

```bash
cd jetson_realtime_1.0
export DISPLAY=:0
python3 scripts/run_full_flow.py --device /dev/video0 --rotate none --show --seconds 60
```

## 致谢

见 `NOTICE`。简要包括：Ultralytics YOLO26-pose 与 LetterBox 几何、OpenCV、NVIDIA TensorRT / VIC / NVJPG、Pose2Sim 的标定与三角化实践、One Euro Filter、COCO-17。

## 许可

Apache-2.0。第三方说明见 `NOTICE`。
