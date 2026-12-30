#!/usr/bin/env bash
# 用目录里的 batch=2 ONNX 生成本机 TensorRT FP16 引擎。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="$ROOT/models/yolo26n-pose_b2.onnx"
TRT="$ROOT/models/yolo26n-pose_fp16_b2.trt"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"

if [[ ! -x "$TRTEXEC" ]]; then
  TRTEXEC="$(command -v trtexec || true)"
fi
if [[ -z "${TRTEXEC}" || ! -x "$TRTEXEC" ]]; then
  echo "未找到 trtexec，请设置 TRTEXEC 或安装 TensorRT"
  exit 1
fi
if [[ ! -f "$ONNX" ]]; then
  echo "缺少 ONNX: $ONNX"
  exit 1
fi

"$TRTEXEC" --onnx="$ONNX" --saveEngine="$TRT" --fp16 --memPoolSize=workspace:2048
echo "写入 $TRT"
