# 模型

默认引擎：`yolo26n-pose_fp16_b2.trt`

- 输入：batch=2，NCHW RGB，640×640，float32，除以 255
- 输出：每只眼 `(300, 57)`，框 4 + 置信度 + 占位 1 + 17×(x, y, conf)

`yolo26n-pose.onnx` 和 `yolo26n-pose_b2.onnx` 用来在本机重建引擎。权重来自 Ultralytics YOLO26n-pose。

```bash
bash scripts/build_engine.sh
```
