#!/usr/bin/env python3
"""跑双目姿态全流程。相机或一段 MJPEG 都可以。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.flow import DEFAULT_CALIB, DEFAULT_ENGINE, FullFlow
from scripts.run_capture_flow import iter_mjpeg


def _person(det: dict | None) -> str:
    if det is None:
        return "无人"
    n = int((det["keypoints"][:, 2] >= 0.25).sum())
    return f"{det['conf']:.2f} / {n}"


def _print_row(index: int, got) -> None:
    print(
        f"帧 {index}  等 {got.wait_ms:.1f}  前处理 {got.prep_ms:.1f}  "
        f"送入 {got.feed_ms:.1f}  推理 {got.infer_ms:.1f}  显示 {got.display_ms:.1f}  "
        f"左 {_person(got.left_det)}  右 {_person(got.right_det)}",
        flush=True,
    )


def _save(path: Path, image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.writing{path.suffix}")
    if not cv2.imwrite(str(tmp), image):
        raise RuntimeError(f"预览写不进去 {tmp}")
    tmp.replace(path)


def _run_device(flow: FullFlow, seconds: float, preview: Path, show: bool = False) -> None:
    rows, last, elapsed = flow.run_device(seconds, show=show)
    if not rows:
        raise RuntimeError("相机没有走出完整的一帧")
    g = rows[0].geometry
    print(
        f"整幅 {rows[0].full_w}x{rows[0].full_h}  转正 {g.src_w}x{g.src_h}  "
        f"pad=({g.pad_left},{g.pad_top})",
        flush=True,
    )

    def mean(name: str) -> float:
        return sum(getattr(row, name) for row in rows) / len(rows)

    print(
        f"完成 {len(rows)} 帧  {len(rows) / elapsed:.1f} fps  "
        f"等帧 {mean('wait_ms'):.2f} ms  前处理 {mean('prep_ms'):.2f} ms  "
        f"送入 {mean('feed_ms'):.2f} ms  推理 {mean('infer_ms'):.2f} ms  "
        f"工作合计 {mean('prep_ms') + mean('feed_ms') + mean('infer_ms'):.2f} ms",
        flush=True,
    )
    print(
        f"录像支路 {flow.record_frames} 帧  "
        f"显示支路 {flow.display_frames} 帧  叠图 {flow.overlay_frames} 帧",
        flush=True,
    )
    if last is not None:
        _save(preview, last)
    print(f"预览 {preview}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjpeg", type=Path)
    ap.add_argument("--device", type=str, default="")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--show", action="store_true", help="把 VIC 播放图开窗")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--rotate", choices=("none", "cw90", "ccw90"), default="cw90")
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--preview", type=Path, default=ROOT / "outputs" / "live.jpg")
    args = ap.parse_args()
    if bool(args.device) == bool(args.mjpeg):
        raise SystemExit("要且只要一个输入：--mjpeg 或 --device")
    flow = FullFlow(args.engine, args.rotate, calib=args.calib)
    try:
        if args.device:
            flow.open_device(args.device, args.width, args.height, args.fps)
            _run_device(flow, args.seconds, args.preview, show=bool(args.show))
            return
        indices = list(range(args.frames))
        last = None
        for index, jpeg in iter_mjpeg(args.mjpeg, indices):
            got = flow.frame(jpeg)
            last = got
            _print_row(index, got)
        if last is not None:
            _save(args.preview, last.preview)
            print(f"预览 {args.preview}", flush=True)
    finally:
        flow.close()


if __name__ == "__main__":
    main()
