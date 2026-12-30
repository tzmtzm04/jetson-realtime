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
