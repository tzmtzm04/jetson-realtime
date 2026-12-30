# 标定

`stereo_sbs.json` 是当前接入这台机器的双目内外参，单眼尺寸 1920×1080。

换相机、换镜头或重新安装后，需要换成对应的标定文件，或运行时传入：

```bash
python3 scripts/run_full_flow.py --device /dev/video0 --calib /path/to/stereo_sbs.json
```
