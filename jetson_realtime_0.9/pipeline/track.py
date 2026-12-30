"""单人框中心追踪。门内不换人，连丢再解锁。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

BoxXYXY = tuple[int, int, int, int]


@dataclass(frozen=True)
class BboxCenterTrackConfig:
    gate_k: float = 0.6
    size_lambda: float = 0.3
    max_miss: int = 8


def box_center_scale(box: BoxXYXY) -> tuple[float, float, float]:
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5, math.hypot(w, h)


def match_cost(
    prev_cx: float,
    prev_cy: float,
    prev_s: float,
    box: BoxXYXY,
    *,
    size_lambda: float,
) -> tuple[float, float]:
    cx, cy, s_new = box_center_scale(box)
    scale = max(1.0, float(prev_s))
    dist = math.hypot(cx - prev_cx, cy - prev_cy) / scale
    size = abs(s_new / scale - 1.0)
    return dist, dist + float(size_lambda) * size


def _box_of(det: dict[str, Any]) -> BoxXYXY | None:
    raw = det.get("box_xyxy")
    if raw is None:
        return None
    try:
        x1, y1, x2, y2 = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError, IndexError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


class EyeBboxCenterTracker:
    """单眼单人：门内取 cost 最小；门外不换人，连丢 max_miss 再解锁。"""

    def __init__(self, cfg: BboxCenterTrackConfig | None = None) -> None:
        self._cfg = cfg or BboxCenterTrackConfig()
        self.reset()

    def reset(self) -> None:
        self._cx = 0.0
        self._cy = 0.0
        self._s = 0.0
        self._locked: dict[str, Any] | None = None
        self._miss = 0

    def _lock(self, det: dict[str, Any], box: BoxXYXY) -> dict[str, Any]:
        cx, cy, s = box_center_scale(box)
        self._cx = cx
        self._cy = cy
        self._s = s
        self._locked = det
        self._miss = 0
        return det

    def select(self, detections: list[dict[str, Any]] | None) -> dict[str, Any] | None:
        dets = list(detections or [])
        if self._locked is None:
            if not dets:
                return None
            best = max(dets, key=lambda d: float(d.get("conf", 0.0)))
            box = _box_of(best)
            if box is None:
                return best
            return self._lock(best, box)

        gate = float(self._cfg.gate_k)
        lam = float(self._cfg.size_lambda)
        best_det: dict[str, Any] | None = None
        best_box: BoxXYXY | None = None
        best_cost = float("inf")
        for det in dets:
            box = _box_of(det)
            if box is None:
                continue
            rel, cost = match_cost(self._cx, self._cy, self._s, box, size_lambda=lam)
            if rel > gate:
                continue
            if cost < best_cost:
                best_cost = cost
                best_det = det
                best_box = box

        if best_det is not None and best_box is not None:
            return self._lock(best_det, best_box)

        self._miss += 1
        if self._miss > int(self._cfg.max_miss):
            self.reset()
            if not dets:
                return None
            best = max(dets, key=lambda d: float(d.get("conf", 0.0)))
            box = _box_of(best)
            if box is None:
                return best
            return self._lock(best, box)
        return self._locked
