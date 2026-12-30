"""按采集序号留下最近的姿态，给显示和外面的计次读。"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PoseSample:
    capture_seq: int
    infer_seq: int
    det_left: dict | None
    det_right: dict | None
    kpts3d: np.ndarray | None
    tri_ok: bool


class PoseStore:
    def __init__(self, *, max_samples: int = 3000) -> None:
        self._history: deque[PoseSample] = deque(maxlen=max(64, int(max_samples)))
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._latest_capture_seq = -1

    def put(self, sample: PoseSample) -> None:
        with self._cv:
            self._history.append(sample)
            self._latest_capture_seq = max(self._latest_capture_seq, int(sample.capture_seq))
            self._cv.notify_all()

    def latest(self) -> PoseSample | None:
        with self._lock:
            if not self._history:
                return None
            return self._history[-1]

    def get(self, capture_seq: int) -> PoseSample | None:
        """只返回同一采集序号的姿态。"""
        want = int(capture_seq)
        with self._lock:
            for sample in reversed(self._history):
                if int(sample.capture_seq) == want:
                    return sample
                if int(sample.capture_seq) < want:
                    break
            return None

    def seqs_after(self, after_seq: int) -> list[int]:
        """返回采集序号大于 after_seq 的姿态序号。"""
        after = int(after_seq)
        with self._lock:
            return [
                int(sample.capture_seq)
                for sample in self._history
                if int(sample.capture_seq) > after
            ]

    @property
    def latest_capture_seq(self) -> int:
        with self._lock:
            return int(self._latest_capture_seq)
