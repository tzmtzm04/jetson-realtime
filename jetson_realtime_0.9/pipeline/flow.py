"""MJPEG tee 给录像。同一路 NVJPG 解完再 tee：前处理读 Y42B，显示只出转正的左眼。
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from capture.flow import CaptureFlow
from pipeline.cuda_runtime import PinnedHostArray
from capture.letterbox422 import LetterboxGeometry, parse_rotate_mode
from pipeline.calib import adapt_stereo_calib_for_eye_rotate, load_stereo_calibration
from pipeline.display import overlay_on_left_eye, render_eyes
from pipeline.display_sync import (
    DISPLAY_RING_FRAMES,
    display_action,
    frame_for_seq,
    left_det_usable,
    newest_frame_after,
    pick_pose_seq_in_ring,
    ring_bounds,
)
from pipeline.one_euro import StereoPose2DOneEuroFilter
from pipeline.pose_runner import PoseRunner
from pipeline.pose_store import PoseSample, PoseStore
from pipeline.postprocess import postprocess_detections
from pipeline.session import SessionWriter, capture_mjpeg_enabled, pose_row
from pipeline.track import EyeBboxCenterTracker
from pipeline.triangulate import triangulate_matched_keypoints
from capture.repo import repo_root

ROOT = repo_root()
DEFAULT_ENGINE = ROOT / "models" / "yolo26n-pose_fp16_b2.trt"
DEFAULT_CALIB = ROOT / "calib" / "stereo_sbs.json"


@dataclass
class PipelineFrame:
    full_w: int
    full_h: int
    geometry: LetterboxGeometry
    wait_ms: float
    prep_ms: float
    feed_ms: float
    infer_ms: float
    display_ms: float
    left_det: dict | None
    right_det: dict | None
    preview: np.ndarray | None

    @property
    def work_ms(self) -> float:
        return self.prep_ms + self.feed_ms + self.infer_ms + self.display_ms


class _Slot:
    def __init__(self, dst: int) -> None:
        self.left_rgb = np.empty((dst, dst, 3), np.uint8)
        self.right_rgb = np.empty((dst, dst, 3), np.uint8)
        self.left_nchw: np.ndarray | None = None
        self.right_nchw: np.ndarray | None = None
        self.batch_nchw: np.ndarray | None = None
        self.pins: list[PinnedHostArray] = []
        self.geometry: LetterboxGeometry | None = None
        self.full_w = 0
        self.full_h = 0
        self.wait_ms = 0.0
        self.prep_ms = 0.0
        self.feed_ms = 0.0
        self.seq = 0
        self.keep = False


class FullFlow:
    def __init__(
        self,
        engine: Path | None = None,
        mode: str = "cw90",
        dst: int = 640,
        calib: Path | None = None,
    ) -> None:
        mode = parse_rotate_mode(mode)
        path = Path(engine) if engine is not None else DEFAULT_ENGINE
        self.left_runner = PoseRunner(path, "左")
        if self.left_runner.input_w != int(dst) or self.left_runner.input_h != int(dst):
            raise ValueError(
                f"引擎输入 {self.left_runner.input_w}x{self.left_runner.input_h}，采集输出 {dst}"
            )
        if self.left_runner.batch_size >= 2:
            self.right_runner = None
            self._pool = None
        else:
            self.right_runner = PoseRunner(path, "右")
            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pose")
        self.capture = CaptureFlow(mode, dst)
        self._dst = int(dst)
        # 三块缓冲：一块推理在读，一块是最新成品，一块采集在写。采集不再等推理还槽。
        self._slots = [_Slot(self._dst) for _ in range(3)]
        self._attach_pinned_inputs()
        self._slot_cv = threading.Condition()
        self._latest: int | None = None
        self._held: int | None = None
        self._prep_dropped = 0
        self._stop = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None
        self._record_thread: threading.Thread | None = None
        self._display_thread: threading.Thread | None = None
        self._display_pull_thread: threading.Thread | None = None
        self._disp_cv = threading.Condition()
        self._disp_frames: list[tuple[int, np.ndarray]] = []
        self._full_w = 3840
        self._full_h = 1080
        self._overlay_armed = False
        self._display_last_shown = -1
        self._display_gen = 0
        self.record_frames = 0
        self.display_frames = 0
        self.overlay_frames = 0
        self._show = False
        self._pose: tuple | None = None
        self._pose_cv = threading.Condition()
        self._sync_left = np.empty((3, self._dst, self._dst), np.float32)
        self._sync_right = np.empty((3, self._dst, self._dst), np.float32)
        self._lock = threading.Lock()
        self._measuring = False
        self._done = 0
        self._samples: list[tuple[float, PipelineFrame]] = []
        self._last_preview: np.ndarray | None = None
        self._last_overlay: np.ndarray | None = None
        self._warm_left = 8
        self._jpeg_cv = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._listener_lock = threading.Lock()
        self._frame_listener = None
        self._fps = 60
        self._device = "/dev/video0"
        self._offline_seq = 0
        self._infer_seq = 0
        self._filter_2d = StereoPose2DOneEuroFilter()
        self._track_left = EyeBboxCenterTracker()
        self._track_right = EyeBboxCenterTracker()
        self.pose_store = PoseStore()
        self._calib = None
        self._calib_loaded = False
        if calib is not None:
            self._calib_path = Path(calib)
        else:
            env_calib = os.environ.get("STEREO_CALIB", "").strip()
            self._calib_path = Path(env_calib) if env_calib else DEFAULT_CALIB
        self._session: SessionWriter | None = None
        self._session_lock = threading.Lock()

    def close(self) -> None:
        try:
            self.stop_session()
        except Exception:
            pass
        self._stop.set()
        slot_cv = getattr(self, "_slot_cv", None)
        if slot_cv is not None:
            with slot_cv:
                slot_cv.notify_all()
        pose_cv = getattr(self, "_pose_cv", None)
        if pose_cv is not None:
            with pose_cv:
                pose_cv.notify_all()
        jpeg_cv = getattr(self, "_jpeg_cv", None)
        if jpeg_cv is not None:
            with jpeg_cv:
                jpeg_cv.notify_all()
        capture_thread = getattr(self, "_capture_thread", None)
        if capture_thread is not None and capture_thread.is_alive():
            capture_thread.join(timeout=3.0)
        infer_thread = getattr(self, "_infer_thread", None)
        if infer_thread is not None and infer_thread.is_alive():
            infer_thread.join(timeout=3.0)
        disp_cv = getattr(self, "_disp_cv", None)
        if disp_cv is not None:
            with disp_cv:
                disp_cv.notify_all()
        for name in ("_record_thread", "_display_pull_thread", "_display_thread"):
            thread = getattr(self, name, None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=3.0)
        capture = getattr(self, "capture", None)
        if capture is not None:
            capture.close()
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        for slot in getattr(self, "_slots", []):
            for pin in getattr(slot, "pins", []):
                pin.free()
            slot.pins = []
        for name in ("left_runner", "right_runner"):
            runner = getattr(self, name, None)
            if runner is not None:
                runner.close()

    def set_frame_listener(self, listener) -> None:
        """每完成一帧姿态就调用 listener(seq, left, right, kpts3d, tri_ok)。在推理线程上，要尽快返回。"""
        with self._listener_lock:
            self._frame_listener = listener

    def jpeg_snapshot(self) -> tuple[bytes | None, int]:
        with self._jpeg_cv:
            return self._jpeg, self._jpeg_seq

    def publish_jpeg(self, jpeg: bytes, gen: int | None = None) -> None:
        with self._jpeg_cv:
            if gen is not None and int(gen) != int(self._display_gen):
                return
            self._jpeg = jpeg
            self._jpeg_seq += 1
            self._jpeg_cv.notify_all()

    def wait_jpeg(self, after_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._jpeg_cv:
            while self._jpeg_seq <= after_seq:
                remain = deadline - time.monotonic()
                if remain <= 0:
                    return self._jpeg, self._jpeg_seq
                self._jpeg_cv.wait(timeout=remain)
            return self._jpeg, self._jpeg_seq

    def open_device(self, device: str, width: int = 3840, height: int = 1080, fps: int = 60) -> None:
        self._fps = max(1, int(fps))
        self._device = str(device)
        self.capture.open_device(device, width, height, fps)

    def start_live(self) -> None:
        """一直采集。不弹窗，直到 close。"""
        if self.capture._device is None:
            raise RuntimeError("还没有打开相机")
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        self._stop.clear()
        self._show = False
        self._pose = None
        self._reset_pose_state()
        self._reset_handoff()
        print("2D One Euro 开 min_cutoff=1.0 beta=0.007", flush=True)
        print("采集不等推理，推理只取最新一帧", flush=True)
        print("显示按同序号原画叠骨架，缺骨架时保持上一帧叠图", flush=True)
        self._reset_display_sync()
        with self._lock:
            self._measuring = True
        self._capture_thread = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, name="infer", daemon=True)
        self._record_thread = threading.Thread(target=self._jpeg_loop, args=("record",), name="record", daemon=True)
        self._display_pull_thread = threading.Thread(target=self._display_pull_loop, name="display-pull", daemon=True)
        self._display_thread = threading.Thread(target=self._display_loop, name="display", daemon=True)
        self._capture_thread.start()
        self._infer_thread.start()
        self._record_thread.start()
        self._display_pull_thread.start()
        self._display_thread.start()

    def frame(self, jpeg: bytes) -> PipelineFrame:
        got = self.capture.frame(jpeg)
        return self._finish(got)

    def pull_device(self, timeout_ms: int = 500) -> PipelineFrame | None:
        got = self.capture.pull_device(timeout_ms)
        if got is None:
            return None
        return self._finish(got)

    def run_device(self, seconds: float, show: bool = False) -> tuple[list[PipelineFrame], np.ndarray | None, float]:
        """采集和推理并行。先丢掉 8 帧，再统计 seconds 秒里完成的帧。show 时把左眼图开窗。"""
        if self.capture._device is None:
            raise RuntimeError("还没有打开相机")
        with self._lock:
            self._samples = []
            self._done = 0
            self._measuring = False
        self._last_preview = None
        self._last_overlay = None
        self.record_frames = 0
        self.display_frames = 0
        self.overlay_frames = 0
        self._pose = None
        self._reset_pose_state()
        self._reset_handoff()
        self._stop.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="capture", daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, name="infer", daemon=True)
        self._record_thread = threading.Thread(target=self._jpeg_loop, args=("record",), name="record", daemon=True)
        self._show = bool(show)
        self._reset_display_sync()
        self._display_pull_thread = threading.Thread(target=self._display_pull_loop, name="display-pull", daemon=True)
        self._display_thread = threading.Thread(target=self._display_loop, name="display", daemon=True)
        self._capture_thread.start()
        self._infer_thread.start()
        self._record_thread.start()
        self._display_pull_thread.start()
        self._display_thread.start()
        deadline = time.perf_counter() + 8.0
        while (
            time.perf_counter() < deadline
            and self._done < self._warm_left
            and not self._stop.is_set()
        ):
            time.sleep(0.02)
        with self._lock:
            self._samples = []
            self._measuring = True
            self.record_frames = 0
            self.display_frames = 0
            self.overlay_frames = 0
        t0 = time.perf_counter()
        end = t0 + seconds
        next_log = t0 + 30.0
        while not self._stop.is_set():
            now = time.perf_counter()
            if now >= end:
                break
            time.sleep(min(0.2, max(0.0, end - now)))
            now = time.perf_counter()
            if now < next_log:
                continue
            with self._lock:
                done = sum(1 for stamp, _frame in self._samples if stamp >= t0)
                record_n = self.record_frames
                display_n = self.display_frames
            print(
                f"已跑 {now - t0:.0f}s  前处理 {done} 帧  录像 {record_n} 帧  显示 {display_n} 帧",
                flush=True,
            )
            next_log += 30.0
        elapsed = time.perf_counter() - t0
        with self._lock:
            self._measuring = False
        self._stop.set()
        with self._pose_cv:
            self._pose_cv.notify_all()
        with self._disp_cv:
            self._disp_cv.notify_all()
        self._capture_thread.join(timeout=3.0)
        self._infer_thread.join(timeout=3.0)
        self._record_thread.join(timeout=3.0)
        pull = self._display_pull_thread
        if pull is not None:
            pull.join(timeout=3.0)
        self._display_thread.join(timeout=3.0)
        with self._lock:
            rows = [frame for stamp, frame in self._samples if t0 <= stamp <= t0 + elapsed]
        preview = self._last_overlay if self._last_overlay is not None else self._last_preview
        return rows, preview, elapsed

    def _reset_handoff(self) -> None:
        with self._slot_cv:
            self._latest = None
            self._held = None
            self._prep_dropped = 0

    def _claim_write_slot(self) -> int:
        """选一块推理没在读、也不是待取最新帧的缓冲。三块里至少有一块，不用等。"""
        with self._slot_cv:
            for index in range(len(self._slots)):
                if index != self._held and index != self._latest:
                    return index
        raise RuntimeError("没有可写的采集槽")

    def _publish_latest(self, index: int) -> None:
        """放下这块。推理还没取走的上一块作废，不挡住下一次采集。"""
        with self._slot_cv:
            if self._latest is not None:
                self._prep_dropped += 1
            self._latest = index
            self._slot_cv.notify()

    def _take_latest(self) -> int | None:
        """拿走当前最新的一块。没有新帧就等；采集已经停并且没有剩余帧时返回 None。"""
        with self._slot_cv:
            while self._latest is None:
                capture_thread = self._capture_thread
                if self._stop.is_set() and (capture_thread is None or not capture_thread.is_alive()):
                    return None
                self._slot_cv.wait(timeout=0.2)
            index = self._latest
            self._latest = None
            self._held = index
            return index

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            index = self._claim_write_slot()
            slot = self._slots[index]
            got = self.capture.pull_device_into(slot.left_rgb, slot.right_rgb, 200)
            if got is None:
                continue
            wait_ms, prep_ms, geo, full_w, full_h, seq = got
            t0 = time.perf_counter()
            self._feed(slot.left_rgb, slot.left_nchw)
            self._feed(slot.right_rgb, slot.right_nchw)
            slot.geometry = geo
            slot.full_w = full_w
            slot.full_h = full_h
            self._full_w = int(full_w)
            self._full_h = int(full_h)
            slot.seq = int(seq)
            slot.wait_ms = wait_ms
            slot.prep_ms = prep_ms
            slot.feed_ms = (time.perf_counter() - t0) * 1000.0
            if self._stop.is_set():
                return
            self._publish_latest(index)

    def _infer_loop(self) -> None:
        while True:
            index = self._take_latest()
            if index is None:
                break
            slot = self._slots[index]
            frame = self._infer_slot(slot)
            with self._lock:
                self._done += 1
                if self._measuring:
                    self._samples.append((time.perf_counter(), frame))
            with self._slot_cv:
                if self._held == index:
                    self._held = None

    def _infer_slot(self, slot: _Slot) -> PipelineFrame:
        t1 = time.perf_counter()
        if self.right_runner is None:
            raw = self.left_runner.infer_pinned(slot.batch_nchw)
            left_raw, right_raw = raw[0], raw[1]
        else:
            assert self._pool is not None
            left_fut = self._pool.submit(self.left_runner.infer_pinned, slot.left_nchw)
            right_fut = self._pool.submit(self.right_runner.infer_pinned, slot.right_nchw)
            left_raw = left_fut.result()
            right_raw = right_fut.result()
        infer_ms = (time.perf_counter() - t1) * 1000.0
        geo = slot.geometry
        assert geo is not None
        left_det, right_det, kpts3d, tri_ok = self._finish_pose(
            int(slot.seq),
            postprocess_detections(left_raw, geo),
            postprocess_detections(right_raw, geo),
        )
        frame = PipelineFrame(
            full_w=slot.full_w,
            full_h=slot.full_h,
            geometry=geo,
            wait_ms=slot.wait_ms,
            prep_ms=slot.prep_ms,
            feed_ms=slot.feed_ms,
            infer_ms=infer_ms,
            display_ms=0.0,
            left_det=left_det,
            right_det=right_det,
            preview=None,
        )
        with self._pose_cv:
            self._pose = (slot.seq, left_det, right_det, slot.full_w, slot.full_h)
            self._pose_cv.notify_all()
        with self._disp_cv:
            self._disp_cv.notify_all()
        with self._listener_lock:
            listener = self._frame_listener
        if listener is not None:
            try:
                listener(int(slot.seq), left_det, right_det, kpts3d, tri_ok)
            except Exception as exc:
                print(f"姿态回调失败: {exc}", flush=True)
        return frame

    def _jpeg_loop(self, branch: str) -> None:
        """把录像支路的 JPEG 拉走。开了会话并且允许录像时写入 session.mjpeg。"""
        while not self._stop.is_set():
            got = self.capture.pull_jpeg(branch, 200)
            if got is None:
                continue
            data, seq = got
            if self._measuring:
                with self._lock:
                    self.record_frames += 1
            session = self._session
            if session is not None:
                session.write_jpeg(int(seq), data)

    def _publish_display_jpeg(self, frame: np.ndarray, gen: int | None = None) -> None:
        import cv2

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok:
            self.publish_jpeg(buf.tobytes(), gen=gen)

    def _reset_display_sync(self) -> None:
        with self._disp_cv:
            self._disp_frames = []
            self._overlay_armed = False
            self._last_overlay = None
            self._display_last_shown = -1
            self._display_gen += 1
            self._disp_cv.notify_all()

    def show_current_frame(self) -> bool:
        """进采集页时丢掉上一页留下的画面，改送当前这一帧。"""
        with self._disp_cv:
            self._display_gen += 1
            gen = int(self._display_gen)
            self._overlay_armed = False
            self._last_overlay = None
            if not self._disp_frames:
                self._disp_cv.notify_all()
                return False
            seq, frame = self._disp_frames[-1]
            sample = self.pose_store.get(int(seq))
            left_det = None if sample is None else sample.det_left
            vis = frame
            if left_det_usable(left_det):
                vis = overlay_on_left_eye(
                    frame,
                    left_det,
                    self._full_w,
                    self._full_h,
                    self.capture.mode,
                )
                self._last_overlay = vis
            self._display_last_shown = int(seq)
            self._last_preview = vis
            self._disp_cv.notify_all()
        self._publish_display_jpeg(vis, gen=gen)
        return True

    def _display_pull_loop(self) -> None:
        """显示支路只留 1 帧。这里马上取走，按序号留在环里，等骨架来取。"""
        while not self._stop.is_set():
            got = self.capture.pull_display(200)
            if got is None:
                continue
            frame, seq = got
            seq = int(seq)
            if seq <= 0:
                continue
            with self._disp_cv:
                self._disp_frames.append((seq, frame))
                if len(self._disp_frames) > DISPLAY_RING_FRAMES:
                    self._disp_frames = self._disp_frames[-DISPLAY_RING_FRAMES:]
                self._disp_cv.notify_all()

    def _display_loop(self) -> None:
        """骨架找同序号原画。叠上之后缺骨架就保持上一帧叠图。"""
        import cv2

        window = "stereo-pose"
        opened = False
        while not self._stop.is_set():
            picked: tuple[int, np.ndarray] | None = None
            hold = False
            gen = 0
            with self._disp_cv:
                gen = int(self._display_gen)
                last_shown = int(self._display_last_shown)
                bounds = ring_bounds(self._disp_frames)
                if bounds is not None:
                    oldest, live = bounds
                    pose_seq = pick_pose_seq_in_ring(
                        self.pose_store.seqs_after(last_shown),
                        last_shown=last_shown,
                        oldest=oldest,
                        live=live,
                    )
                    if pose_seq is not None:
                        frame = frame_for_seq(self._disp_frames, pose_seq)
                        if frame is not None:
                            sample = self.pose_store.get(pose_seq)
                            left_det = None if sample is None else sample.det_left
                            if left_det_usable(left_det):
                                picked = (pose_seq, frame)
                            else:
                                self._display_last_shown = max(last_shown, int(pose_seq))
                        else:
                            self._display_last_shown = max(last_shown, int(pose_seq))
                    if picked is None:
                        action = display_action(
                            usable=False,
                            overlay_armed=bool(self._overlay_armed),
                        )
                        if action == "hold":
                            hold = True
                        else:
                            picked = newest_frame_after(
                                self._disp_frames, int(self._display_last_shown)
                            )
                if picked is None:
                    self._disp_cv.wait(timeout=0.05)
            if hold:
                with self._disp_cv:
                    stale = int(self._display_gen) != gen
                    armed = bool(self._overlay_armed)
                    held = self._last_overlay
                if stale:
                    continue
                if armed and held is not None:
                    self._publish_display_jpeg(held, gen=gen)
                    self._last_preview = held
                if opened:
                    cv2.waitKey(1)
                continue
            if picked is None:
                if opened:
                    cv2.waitKey(1)
                continue
            seq, frame = picked
            with self._disp_cv:
                if int(self._display_gen) != gen:
                    continue
                if int(seq) <= int(self._display_last_shown):
                    continue
            sample = self.pose_store.get(seq)
            left_det = None if sample is None else sample.det_left
            usable = left_det_usable(left_det)
            action = display_action(
                usable=usable,
                overlay_armed=bool(self._overlay_armed),
            )
            if action == "overlay":
                frame = overlay_on_left_eye(
                    frame,
                    left_det,
                    self._full_w,
                    self._full_h,
                    self.capture.mode,
                )
            elif action == "hold" and self._last_overlay is not None:
                frame = self._last_overlay
            with self._disp_cv:
                if int(self._display_gen) != gen:
                    continue
                if action == "overlay":
                    self._last_overlay = frame
                    self._overlay_armed = True
                self._display_last_shown = int(seq)
            self._publish_display_jpeg(frame, gen=gen)
            self._last_preview = frame
            if self._measuring:
                with self._lock:
                    self.display_frames += 1
                    if action == "overlay":
                        self.overlay_frames += 1
            if not self._show:
                continue
            try:
                if not opened:
                    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(window, int(frame.shape[1]), int(frame.shape[0]))
                    cv2.moveWindow(window, 80, 40)
                    try:
                        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
                    except Exception:
                        pass
                    opened = True
                    print(f"显示窗口 {window} {frame.shape[1]}x{frame.shape[0]}", flush=True)
                cv2.imshow(window, frame)
                cv2.waitKey(1)
            except Exception as exc:
                print(f"显示窗口失败: {exc}", flush=True)
                self._show = False
        if opened:
            cv2.destroyWindow(window)

    def start_session(self, directory: Path | str, session_id: str) -> None:
        """开始写 session_pose.jsonl。CAPTURE_MJPEG 不是 0 时同时写 session.mjpeg 和索引。"""
        self.stop_session()
        writer = SessionWriter(
            Path(directory),
            session_id=str(session_id),
            fps=int(self._fps),
            device=self._device,
            calib_path=str(self._calib_path),
            write_video=capture_mjpeg_enabled(),
        )
        with self._session_lock:
            self._session = writer
        video = "写 session.mjpeg" if writer.write_video else "不写视频，只留姿态"
        print(f"开录 {session_id} {video}", flush=True)

    def stop_session(self) -> dict | None:
        with self._session_lock:
            writer = self._session
            self._session = None
        if writer is None:
            return None
        meta = writer.close()
        print(
            f"停录 {writer.session_id} pose={meta['frames_pose']} video={meta['frames_recorded']}",
            flush=True,
        )
        return meta

    def _reset_pose_state(self) -> None:
        self._filter_2d.reset()
        self._track_left.reset()
        self._track_right.reset()
        self._infer_seq = 0

    def _ensure_calib(self):
        if self._calib_loaded:
            return self._calib
        self._calib_loaded = True
        path = self._calib_path
        if not path.is_file():
            print(f"没有标定 {path}，不三角化", flush=True)
            self._calib = None
            return None
        raw = load_stereo_calibration(path)
        self._calib = adapt_stereo_calib_for_eye_rotate(raw, self.capture.mode)
        print(f"标定 {path.name} eye_rotate={self.capture.mode}", flush=True)
        return self._calib

    def _finish_pose(self, seq: int, left_dets: list[dict], right_dets: list[dict]):
        left = self._track_left.select(left_dets)
        right = self._track_right.select(right_dets)
        left, right = self._smooth_dets(int(seq), left, right)
        kpts3d = None
        tri_ok = False
        calib = self._ensure_calib()
        if calib is not None and left is not None and right is not None:
            kl = left["keypoints"]
            kr = right["keypoints"]
            kpts3d = triangulate_matched_keypoints(
                kl[:, :2],
                kr[:, :2],
                calib,
                min_conf=0.0,
                conf_left=kl[:, 2],
                conf_right=kr[:, 2],
            )
            tri_ok = kpts3d is not None and float(np.asarray(kpts3d)[:, 3].sum()) > 0
        infer_seq = self._infer_seq
        self._infer_seq += 1
        self.pose_store.put(
            PoseSample(
                capture_seq=int(seq),
                infer_seq=int(infer_seq),
                det_left=left,
                det_right=right,
                kpts3d=None if kpts3d is None else np.asarray(kpts3d, dtype=np.float32),
                tri_ok=bool(tri_ok),
            )
        )
        session = self._session
        if session is not None:
            session.write_pose(
                pose_row(
                    capture_seq=int(seq),
                    infer_seq=int(infer_seq),
                    tri_ok=bool(tri_ok),
                    kpts3d=kpts3d,
                    left=left,
                    right=right,
                )
            )
        return left, right, kpts3d, tri_ok

    def _smooth_dets(self, seq: int, left_det: dict | None, right_det: dict | None):
        """时间轴用采集序号 / fps，滤完再叠图、再交给外面。"""
        timestamp = float(seq) / max(float(self._fps), 1.0)
        return self._filter_2d.filter_pair(timestamp, left_det, right_det)

    def _attach_pinned_inputs(self) -> None:
        """每块槽一份锁页输入。采集直接写进去，推理只做进显存。"""
        runner = self.left_runner
        height = int(runner.input_h)
        width = int(runner.input_w)
        for slot in self._slots:
            if runner.batch_size >= 2:
                pin = PinnedHostArray(runner.batch_size * 3 * height * width, np.float32)
                slot.pins.append(pin)
                slot.batch_nchw = pin.array.reshape(runner.batch_size, 3, height, width)
                slot.left_nchw = slot.batch_nchw[0]
                slot.right_nchw = slot.batch_nchw[1]
            else:
                for attr in ("left_nchw", "right_nchw"):
                    pin = PinnedHostArray(3 * height * width, np.float32)
                    slot.pins.append(pin)
                    setattr(slot, attr, pin.array.reshape(3, height, width))

    def _feed(self, rgb: np.ndarray, dst: np.ndarray) -> None:
        dst[0] = rgb[:, :, 0]
        dst[1] = rgb[:, :, 1]
        dst[2] = rgb[:, :, 2]
        dst *= 1.0 / 255.0

    def _finish(self, got) -> PipelineFrame:
        t0 = time.perf_counter()
        self._feed(got.left.rgb, self._sync_left)
        self._feed(got.right.rgb, self._sync_right)
        feed_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        if self.right_runner is None:
            raw = self.left_runner.infer_nchw(np.stack((self._sync_left, self._sync_right), axis=0))
            left_raw, right_raw = raw[0], raw[1]
        else:
            assert self._pool is not None
            left_fut = self._pool.submit(self.left_runner.infer_nchw, self._sync_left)
            right_fut = self._pool.submit(self.right_runner.infer_nchw, self._sync_right)
            left_raw = left_fut.result()
            right_raw = right_fut.result()
        infer_ms = (time.perf_counter() - t1) * 1000.0
        geo = got.left.geometry
        t2 = time.perf_counter()
        self._offline_seq += 1
        left_det, right_det, _kpts3d, _tri_ok = self._finish_pose(
            self._offline_seq,
            postprocess_detections(left_raw, geo),
            postprocess_detections(right_raw, geo),
        )
        preview = render_eyes(got.left.rgb, got.right.rgb, left_det, right_det, geo)
        display_ms = (time.perf_counter() - t2) * 1000.0
        return PipelineFrame(
            full_w=got.full_w,
            full_h=got.full_h,
            geometry=geo,
            wait_ms=got.decode_ms,
            prep_ms=got.color_ms,
            feed_ms=feed_ms,
            infer_ms=infer_ms,
            display_ms=display_ms,
            left_det=left_det,
            right_det=right_det,
            preview=preview,
        )
