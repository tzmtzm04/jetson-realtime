# jetson-realtime

私有仓库。这里放同一版双目人体姿态流程的两份交付：

| 目录 | 内容 |
|---|---|
| `jetson_realtime_0.9` | 未编译源码 |
| `jetson_realtime_1.0` | Nuitka 二进制，可单独运行 |

相较于之前的版本，这一版流程更快、更准。

之前的实时路径要么把 JPEG 解成整幅 RGB 再 letterbox，要么先收到 4:2:0 / NV12。这一版用 NVJPG 停在 4:2:2，CPU 一次完成上采样、转 RGB、旋转和 letterbox。实时姿态大约 59 fps，接近相机的 60 fps。送进网络的 640 与官方 libjpeg 再转正再 letterbox 对齐；C1 有人画面 96 张上，骨架位移是 0。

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
