#!/usr/bin/env bash
# 将 0.9 源码编成二进制，写入并列的 jetson_realtime_1.0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
DEST="${BINARY_DEST:-$PARENT/jetson_realtime_1.0}"
NUITKA_OUT="${NUITKA_OUT:-$ROOT/build/nuitka}"

echo "源: $ROOT"
echo "目标: $DEST"

cd "$ROOT"
bash "$ROOT/scripts/compile_nuitka.sh"
if [[ ! -f "$NUITKA_OUT/.compile_ok" ]]; then
  echo "ERROR: 缺少 Nuitka 产物标记 $NUITKA_OUT/.compile_ok" >&2
  exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST/build" "$DEST/scripts" "$DEST/models" "$DEST/calib"

cp -a "$NUITKA_OUT"/capture.cpython-*.so "$NUITKA_OUT"/pipeline.cpython-*.so "$DEST/"
cp -a "$ROOT"/build/libnvjpg_vic_eyes.so \
      "$ROOT"/build/libnvmm_cpu.so \
      "$ROOT"/build/libnvmm_letterbox.so \
      "$ROOT"/build/libyuv422_rgb.so \
      "$DEST/build/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT/models/" "$DEST/models/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT/calib/" "$DEST/calib/"
cp -a "$ROOT/scripts/run_full_flow.py" "$ROOT/scripts/run_capture_flow.py" "$ROOT/scripts/build_engine.sh" "$DEST/scripts/"
for f in LICENSE NOTICE CITATION.cff; do
  if [[ -f "$ROOT/$f" ]]; then
    cp -a "$ROOT/$f" "$DEST/$f"
  fi
done

cat > "$DEST/README.md" <<'EOF'
# 双目人体姿态 1.0

这是一份可以单独运行的二进制流程。输入是一路左右并排的 MJPEG，输出左右眼 17 点和三角化后的三维点。内部 `capture`、`pipeline` 已编成 Nuitka `.so`。

相较于之前的版本，这一版流程更快、更准。实时姿态大约 59 fps，接近相机的 60 fps。在没有牺牲精度的前提下优化了计算速度。

平台是 Jetson。默认相机格式是 `3840×1080`、约 60 fps 的并排 MJPEG。姿态网络是 YOLO26n-pose，TensorRT FP16，输入 640×640。

## 目录

| 路径 | 内容 |
|---|---|
| `capture.cpython-*-linux-gnu.so` `pipeline.cpython-*-linux-gnu.so` | 采集、前处理、推理、显示 |
| `build/*.so` | NVJPG / VIC / letterbox 原生库 |
| `models/yolo26n-pose_fp16_b2.trt` | 本机已编好的 batch=2 引擎 |
| `models/yolo26n-pose_b2.onnx` | 重建引擎用 |
| `calib/stereo_sbs.json` | 当前这台相机的双目标定。换相机要重标 |
| `scripts/run_full_flow.py` | 全流程 |
| `scripts/run_capture_flow.py` | 只跑到左右眼 640 RGB |

引擎跟 GPU 架构和 TensorRT 版本绑定。换机器后用 `scripts/build_engine.sh` 重建。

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
EOF

cat > "$DEST/README_1.0.md" <<'EOF'
# jetson_realtime_1.0（Nuitka 二进制）

由并列的 `jetson_realtime_0.9` 编译得到。`capture`、`pipeline` 为 `.so`，入口脚本保持明文。

相较于之前的版本，这一版流程更快、更准。

| 项 | 说明 |
|----|------|
| 形态 | `pack_mode=binary`（内部实现无明文 `.py`） |
| 源 | `jetson_realtime_0.9` 未编译源码 |
| 自检 | `python3 -c "from pipeline.flow import FullFlow; print('ok')"` |

重新打包：

```bash
bash jetson_realtime_0.9/scripts/pack_binary.sh
```

预印本出来之前，请引用本仓库（`CITATION.cff`）。第三方说明见 `NOTICE`。许可 Apache-2.0。
EOF

cat > "$DEST/PYTHONPATH.env" <<'EOF'
# 使用方式：
#   cd jetson_realtime_1.0
#   export PYTHONPATH=$(pwd)
#   python3 -c "from pipeline.flow import FullFlow; print('ok')"
export PYTHONPATH="jetson_realtime_1.0:$PYTHONPATH"
EOF

# 硬校验：内部实现不得残留明文 .py
if find "$DEST" \( -path '*/capture/*.py' -o -path '*/pipeline/*.py' -o -name 'capture.py' -o -name 'pipeline.py' \) | grep -q .; then
  echo "ERROR: 二进制包内发现内部 .py 泄露:" >&2
  find "$DEST" \( -path '*/capture/*.py' -o -path '*/pipeline/*.py' \) >&2
  exit 1
fi
if ! find "$DEST" -maxdepth 1 -name 'capture.cpython-*.so' | grep -q .; then
  echo "ERROR: 缺少 capture 编译产物" >&2
  exit 1
fi
if ! find "$DEST" -maxdepth 1 -name 'pipeline.cpython-*.so' | grep -q .; then
  echo "ERROR: 缺少 pipeline 编译产物" >&2
  exit 1
fi
if find "$DEST" -type l | grep -q .; then
  echo "ERROR: 二进制交付包含 symlink:" >&2
  find "$DEST" -type l -exec ls -la {} \; >&2
  exit 1
fi
if grep -RInE '/home/[^/]+/|/Users/[^/]+/' "$DEST" \
    --exclude='*.so' --exclude='*.trt' --exclude='*.onnx' --exclude='*.engine' \
    --exclude='*.mjpeg' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' \
    --exclude-dir=outputs 2>/dev/null | grep -q .; then
  echo "ERROR: 交付包文本含本机绝对路径:" >&2
  grep -RInE '/home/[^/]+/|/Users/[^/]+/' "$DEST" \
    --exclude='*.so' --exclude='*.trt' --exclude='*.onnx' --exclude='*.engine' \
    --exclude='*.mjpeg' --exclude='*.bin' --exclude='*.pt' --exclude='*.pth' \
    --exclude-dir=outputs 2>/dev/null | head -40 >&2
  exit 1
fi
if [[ ! -f "$DEST/calib/stereo_sbs.json" ]]; then
  echo "ERROR: 缺少实拷标定 $DEST/calib/stereo_sbs.json" >&2
  exit 1
fi
if [[ ! -f "$DEST/models/yolo26n-pose_fp16_b2.trt" ]]; then
  echo "ERROR: 缺少实拷引擎 $DEST/models/yolo26n-pose_fp16_b2.trt" >&2
  exit 1
fi
for so in libnvjpg_vic_eyes.so libnvmm_cpu.so libnvmm_letterbox.so libyuv422_rgb.so; do
  if [[ ! -f "$DEST/build/$so" ]]; then
    echo "ERROR: 缺少原生库 $DEST/build/$so" >&2
    exit 1
  fi
done

nuitka_ver="$(grep -E '^nuitka=' "$NUITKA_OUT/.compile_ok" | head -1 | cut -d= -f2-)"
so_count="$(grep -E '^so_count=' "$NUITKA_OUT/.compile_ok" | head -1 | cut -d= -f2-)"
cat > "$DEST/PACK_SOURCE.txt" <<EOF
pack_mode=binary
portable=1
assets=copied
name=jetson_realtime_1.0
source=jetson_realtime_0.9
packed_at=$(date -Iseconds)
nuitka=$nuitka_ver
so_count=$so_count
arch=$(uname -m)
python=$(python3 -c 'import sys; print("%d.%d"%sys.version_info[:2])')
EOF

echo "完成: $DEST"
du -sh "$DEST"
find "$DEST" -maxdepth 2 -name '*.so' | sort
