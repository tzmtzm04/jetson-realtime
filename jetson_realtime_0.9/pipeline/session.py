"""会话落盘：session.mjpeg、session_index.jsonl、session_pose.jsonl、session_meta.json。

录像是否写入看 CAPTURE_MJPEG：未设置时写，显式 0 时只留姿态。
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np


def capture_mjpeg_enabled() -> bool:
    raw = os.environ.get("CAPTURE_MJPEG", "1").strip().lower()
    return raw not in {"0", "off", "false", "no"}


def _det_fields(row: dict, side: str, det: dict | None) -> None:
    if det is None:
        return
    kpts = det.get("keypoints")
    if kpts is not None:
        row[f"det_{side}_kpts"] = np.asarray(kpts, dtype=np.float32).tolist()
    box = det.get("box_xyxy")
    if box is not None:
        row[f"det_{side}_box"] = [int(v) for v in box[:4]]
    if det.get("conf") is not None:
        row[f"det_{side}_box_conf"] = float(det["conf"])


def pose_row(
    *,
    capture_seq: int,
    infer_seq: int,
    tri_ok: bool,
    kpts3d: np.ndarray | None,
    left: dict | None,
    right: dict | None,
) -> dict:
    row: dict = {
        "capture_seq": int(capture_seq),
        "infer_seq": int(infer_seq),
        "tri_ok": bool(tri_ok),
    }
    if kpts3d is not None:
        row["kpts3d"] = np.asarray(kpts3d, dtype=np.float32).tolist()
    _det_fields(row, "left", left)
    _det_fields(row, "right", right)
    return row


class SessionWriter:
    """推理线程丢进行列，写盘在自己的线程。"""

    def __init__(
        self,
        directory: Path,
        *,
        session_id: str,
        fps: int,
        device: str,
        calib_path: str,
        write_video: bool,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session_id = str(session_id)
        self.fps = int(fps)
        self.device = str(device)
        self.calib_path = str(calib_path)
        self.write_video = bool(write_video)
        self._q: queue.Queue = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="session04", daemon=True)
        self._t0 = time.time()
        self.frames_pose = 0
        self.frames_recorded = 0
        self._thread.start()

    def write_pose(self, row: dict) -> None:
        self._put(("pose", row))

    def write_jpeg(self, capture_seq: int, jpeg: bytes) -> None:
        if not self.write_video or not jpeg:
            return
        self._put(("jpeg", int(capture_seq), jpeg))

    def _put(self, item: tuple) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def close(self) -> dict:
        self._stop.set()
        self._put(("stop",))
        self._thread.join(timeout=3.0)
        elapsed = max(0.0, time.time() - self._t0)
        meta = {
            "width": 3840,
            "height": 1080,
            "fps": self.fps,
            "device": self.device,
            "calib_path": self.calib_path,
            "session_id": self.session_id,
            "pose_file": "session_pose.jsonl",
            "video_file": "session.mjpeg",
            "index_file": "session_index.jsonl",
            "frames_pose": int(self.frames_pose),
            "frames_recorded": int(self.frames_recorded),
            "frames_submitted": int(self.frames_recorded),
            "duration_sec": round(elapsed, 3),
            "duration_wall_sec": round(elapsed, 3),
            "realtime_preview_mode": "stereo_pose",
        }
        (self.directory / "session_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return meta

    def _run(self) -> None:
        pose_fp = (self.directory / "session_pose.jsonl").open("w", encoding="utf-8")
        media_fp = None
        index_fp = None
        offset = 0
        if self.write_video:
            media_fp = (self.directory / "session.mjpeg").open("wb")
            index_fp = (self.directory / "session_index.jsonl").open("w", encoding="utf-8")
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                kind = item[0]
                if kind == "stop":
                    break
                if kind == "pose":
                    pose_fp.write(json.dumps(item[1], ensure_ascii=False) + "\n")
                    self.frames_pose += 1
                elif kind == "jpeg" and media_fp is not None and index_fp is not None:
                    _kind, seq, data = item
                    size = len(data)
                    media_fp.write(data)
                    index_fp.write(
                        json.dumps(
                            {
                                "offset": offset,
                                "size": size,
                                "capture_seq": int(seq),
                                "pts_ns": 0,
                                "is_keyframe": True,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    offset += size
                    self.frames_recorded += 1
        finally:
            pose_fp.flush()
            pose_fp.close()
            if media_fp is not None:
                media_fp.flush()
                media_fp.close()
            if index_fp is not None:
                index_fp.flush()
                index_fp.close()
