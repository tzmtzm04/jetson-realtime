"""显示：骨架找原画。有一帧骨架，就取同一序号的原画来叠。

原画先按采集序号留在环里。叠图时先取环内最新、且还没显示过的骨架，
再按这个序号取出对应原画。第一次叠上之前可以送原画；叠上之后如果暂时没有
新骨架，继续送上一帧已经叠好的画面，骨架留在身上。
"""

from __future__ import annotations

from typing import Any

import numpy as np

DISPLAY_RING_FRAMES = 32


def left_det_usable(det: dict[str, Any] | None) -> bool:
    if det is None:
        return False
    kpts = det.get("keypoints")
    if kpts is None:
        return False
    arr = np.asarray(kpts)
    return arr.ndim == 2 and arr.shape[0] >= 5 and arr.shape[1] >= 2


def ring_bounds(frames: list[tuple[int, np.ndarray]]) -> tuple[int, int] | None:
    if not frames:
        return None
    seqs = [int(seq) for seq, _frame in frames]
    return min(seqs), max(seqs)


def frame_for_seq(
    frames: list[tuple[int, np.ndarray]],
    capture_seq: int,
) -> np.ndarray | None:
    want = int(capture_seq)
    for seq, frame in reversed(frames):
        if int(seq) == want:
            return frame
    return None


def newest_frame_after(
    frames: list[tuple[int, np.ndarray]],
    last_shown: int,
) -> tuple[int, np.ndarray] | None:
    """没有可配对骨架时，取还没显示过的最新原画，保证画面继续送出。"""
    chosen: tuple[int, np.ndarray] | None = None
    for seq, frame in frames:
        seq = int(seq)
        if seq <= int(last_shown):
            continue
        if chosen is None or seq > chosen[0]:
            chosen = (seq, frame)
    return chosen


def pick_pose_seq_in_ring(
    pose_seqs: list[int],
    *,
    last_shown: int,
    oldest: int,
    live: int,
) -> int | None:
    """取环内、且尚未显示过的最新骨架序号。"""
    best: int | None = None
    for seq in pose_seqs:
        seq = int(seq)
        if seq <= int(last_shown):
            continue
        if seq < int(oldest) or seq > int(live):
            continue
        if best is None or seq > best:
            best = seq
    return best


def display_action(*, usable: bool, overlay_armed: bool = False) -> str:
    """返回 overlay、hold 或 raw。叠上之后缺骨架就保持上一帧叠图。"""
    if usable:
        return "overlay"
    if overlay_armed:
        return "hold"
    return "raw"
