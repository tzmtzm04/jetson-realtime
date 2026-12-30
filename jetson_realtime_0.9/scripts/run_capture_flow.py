#!/usr/bin/env python3
"""跑采集前处理。输入是一段 MJPEG，或相机的 JPEG。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capture.flow import CaptureFlow


def iter_mjpeg(path: Path, indices: list[int]):
    want = set(indices)
    found: dict[int, bytes] = {}
    index = 0
    last = max(indices)
    with path.open("rb") as f:
        buf = b""
        while index <= last and len(found) < len(want):
            chunk = f.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            while True:
                i = buf.find(b"\xff\xd8")
                if i < 0:
                    buf = buf[-1:]
                    break
                j = buf.find(b"\xff\xd9", i + 2)
                if j < 0:
                    buf = buf[i:]
                    break
                if index in want:
                    found[index] = buf[i : j + 2]
                index += 1
                buf = buf[j + 2 :]
                if index > last:
                    break
    missing = [i for i in indices if i not in found]
    if missing:
        raise RuntimeError(f"MJPEG 里没有这些帧: {missing}")
    for i in indices:
        yield i, found[i]


def iter_device(device: str, width: int, height: int, fps: int, count: int):
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    pipeline = Gst.parse_launch(
        f"v4l2src device={device} io-mode=2 ! "
        f"image/jpeg,width={width},height={height},framerate={fps}/1 ! "
        "appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true"
    )
    sink = pipeline.get_by_name("sink")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        for i in range(count):
            sample = sink.emit("try-pull-sample", 2 * Gst.SECOND)
            if sample is None:
                raise RuntimeError(f"{device} 2 秒内没有 JPEG")
            buf = sample.get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError("appsink map 失败")
            try:
                payload = bytes(info.data)
            finally:
                buf.unmap(info)
            yield i, payload
    finally:
        pipeline.set_state(Gst.State.NULL)


def _run_device(flow: CaptureFlow, frames: int) -> None:
    """相机直接进流式 NVJPG。先丢掉约 1 秒，再统计 frames 帧。"""
    deadline = time.perf_counter() + 1.0
    while time.perf_counter() < deadline:
        if flow.pull_device(500) is None:
            break
    rows = []
    t0 = time.perf_counter()
    for index in range(frames):
        got = flow.pull_device(2000)
        if got is None:
            raise RuntimeError("相机 2 秒内没有帧")
        rows.append(got)
        if index == 0:
            g = got.left.geometry
            print(
                f"整幅 {got.full_w}x{got.full_h}  转正后 "
                f"{g.src_w}x{g.src_h} → {g.dst_w}  "
                f"scale={g.scale:.6f} pad=({g.pad_left},{g.pad_top})",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    produced = flow._device.produced if flow._device is not None else 0
    flow.close()

    def mean(name: str) -> float:
        return sum(getattr(row, name) for row in rows) / len(rows)
    print(
        f"完成 {len(rows)} 帧  {len(rows) / elapsed:.1f} fps  "
        f"等帧 {mean('decode_ms'):.2f} ms  GPU {mean('color_ms'):.2f} ms  "
        f"合计 {mean('crop_ms') + mean('color_ms') + mean('warp_ms'):.2f} ms  "
        f"解码输出累计 {produced}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjpeg", type=Path)
    ap.add_argument("--index", type=int, nargs="*", default=None)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--rotate", choices=("none", "cw90", "ccw90"), default="cw90")
    args = ap.parse_args()
    if bool(args.device) == bool(args.mjpeg):
        raise SystemExit("要且只要一个输入：--mjpeg 或 --device")
    indices = list(args.index) if args.index else list(range(args.frames))
    flow = CaptureFlow(args.rotate)
    if args.device:
        flow.open_device(args.device, args.width, args.height, args.fps)
        _run_device(flow, args.frames)
        return
    source = iter_mjpeg(args.mjpeg, indices)
    t0 = time.perf_counter()
    n = 0
    try:
        for index, jpeg in source:
            got = flow.frame(jpeg)
            n += 1
            if n == 1:
                g = got.left.geometry
                print(
                    f"整幅 {got.full_w}x{got.full_h}  转正后 "
                    f"{g.src_w}x{g.src_h} → {g.dst_w}  "
                    f"scale={g.scale:.6f} pad=({g.pad_left},{g.pad_top})",
                    flush=True,
                )
            print(
                f"帧 {index}  nvjpg+vic {got.nvjpg_ms:.1f} ms  "
                f"letterbox {got.letterbox_ms:.1f} ms  "
                f"640 {got.left.rgb.shape} {got.right.rgb.shape}",
                flush=True,
            )
    finally:
        flow.close()
    if n:
        print(f"共 {n} 帧  墙钟 {(time.perf_counter() - t0) * 1000.0 / n:.1f} ms/帧", flush=True)


if __name__ == "__main__":
    main()
