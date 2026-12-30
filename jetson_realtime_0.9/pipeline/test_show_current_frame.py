"""进采集页时先送当前帧，旧叠图不能再盖回去。"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from pipeline.flow import FullFlow
from pipeline.pose_store import PoseStore


def _flow_with_frames() -> FullFlow:
    flow = FullFlow.__new__(FullFlow)
    flow._disp_cv = threading.Condition()
    flow._jpeg_cv = threading.Condition()
    flow._jpeg = None
    flow._jpeg_seq = 0
    flow._disp_frames = []
    flow._overlay_armed = True
    flow._last_overlay = np.full((8, 8, 3), 7, np.uint8)
    flow._display_last_shown = 3
    flow._display_gen = 1
    flow._last_preview = flow._last_overlay
    flow._full_w = 8
    flow._full_h = 8
    flow.pose_store = PoseStore()
    flow.capture = SimpleNamespace(mode="cw90")
    old = np.full((8, 8, 3), 11, np.uint8)
    current = np.full((8, 8, 3), 200, np.uint8)
    flow._disp_frames = [(3, old), (9, current)]
    return flow


def test_show_current_frame_publishes_newest_and_disarms_hold() -> None:
    flow = _flow_with_frames()
    published: list[np.ndarray] = []

    def _capture(frame: np.ndarray, gen: int | None = None) -> None:
        published.append(np.asarray(frame).copy())
        FullFlow._publish_display_jpeg(flow, frame, gen=gen)

    flow._publish_display_jpeg = _capture  # type: ignore[method-assign]
    assert flow.show_current_frame() is True
    assert flow._display_last_shown == 9
    assert flow._overlay_armed is False
    assert published
    assert int(published[-1][0, 0, 0]) == 200
    data, seq = flow.jpeg_snapshot()
    assert data
    assert seq == 1


def test_stale_hold_cannot_overwrite_current_frame() -> None:
    flow = _flow_with_frames()
    stale = np.full((8, 8, 3), 7, np.uint8)
    assert flow.show_current_frame() is True
    current, seq = flow.jpeg_snapshot()
    assert current
    flow._publish_display_jpeg(stale, gen=1)
    after, after_seq = flow.jpeg_snapshot()
    assert after_seq == seq
    assert after == current
