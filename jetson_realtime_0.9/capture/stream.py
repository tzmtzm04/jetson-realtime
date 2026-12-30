"""流式 NVJPG。硬件块随管道打开，不按帧重建。"""

from __future__ import annotations

import ctypes
import time

import numpy as np
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

from capture.nvjpg import NvjpgEyes

Gst.init(None)


class _PyGBoxed(ctypes.Structure):
    _fields_ = [
        ("ob_refcnt", ctypes.c_ssize_t),
        ("ob_type", ctypes.c_void_p),
        ("boxed", ctypes.c_void_p),
        ("gtype", ctypes.c_size_t),
    ]


def gst_boxed_ptr(obj: object) -> int:
    boxed = ctypes.cast(id(obj), ctypes.POINTER(_PyGBoxed)).contents.boxed
    if not boxed:
        raise RuntimeError("拿不到 GstBuffer 指针")
    return int(boxed)


class NvjpgStream:
    """appsrc 送 JPEG，或相机直接送进 nvv4l2decoder。"""

    def __init__(self, hw: NvjpgEyes, pipeline: str) -> None:
        self._hw = hw
        self._y_cap = 1920 * 1080
        self._c_cap = 960 * 1080
        self.pipeline = Gst.parse_launch(pipeline)
        self.src = self.pipeline.get_by_name("src")
        self.sink = self.pipeline.get_by_name("sink")
        self.sink_record = self.pipeline.get_by_name("sink_record")
        self.sink_display = self.pipeline.get_by_name("sink_display")
        if self.sink is None:
            raise RuntimeError("管道里没有前处理 appsink")
        self.pipeline.set_state(Gst.State.PLAYING)
        self.produced = 0
        dec = self.pipeline.get_by_name("dec")
        if dec is not None:
            pad = dec.get_static_pad("src")
            pad.add_probe(Gst.PadProbeType.BUFFER, self._count_produced)
        tee = self.pipeline.get_by_name("mjpeg_tee")
        if tee is not None:
            sink_pad = tee.get_static_pad("sink")
            if sink_pad is not None:
                sink_pad.add_probe(Gst.PadProbeType.BUFFER, self._stamp_camera)
        self._camera_seq = 0

    def _count_produced(self, _pad, info):
        self.produced += 1
        buf = info.get_buffer()
        if buf is not None:
            buf.offset = int(self.produced)
        return Gst.PadProbeReturn.OK

    def _stamp_camera(self, _pad, info):
        self._camera_seq = int(getattr(self, "_camera_seq", 0)) + 1
        buf = info.get_buffer()
        if buf is not None:
            buf.offset = int(self._camera_seq)
        return Gst.PadProbeReturn.OK

    @staticmethod
    def _buffer_seq(sample) -> int:
        buf = sample.get_buffer() if sample is not None else None
        if buf is None:
            return -1
        seq = int(buf.offset)
        return seq if seq > 0 else -1

    def close(self) -> None:
        pipe = getattr(self, "pipeline", None)
        if pipe is not None:
            pipe.set_state(Gst.State.NULL)
            self.pipeline = None

    def _use(self, sample, process):
        buf = sample.get_buffer()
        ptr = gst_boxed_ptr(buf)
        if process is None:
            return self._hw.crop_gst(ptr, self._y_cap, self._c_cap)
        return process(ptr)

    def push(self, jpeg: bytes, process=None):
        """送一帧并等解码结果。process 在缓冲释放前读 NVMM。返回结果、解码等待毫秒、处理毫秒。"""
        gst_buf = Gst.Buffer.new_allocate(None, len(jpeg), None)
        gst_buf.fill(0, jpeg)
        t0 = time.perf_counter()
        ret = self.src.emit("push-buffer", gst_buf)
        if ret != Gst.FlowReturn.OK:
            raise RuntimeError(f"appsrc 推送失败 {ret}")
        sample = self.sink.emit("try-pull-sample", 2 * Gst.SECOND)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        if sample is None:
            raise RuntimeError("流式 NVJPG 2 秒内没有输出")
        t1 = time.perf_counter()
        result = self._use(sample, process)
        step_ms = (time.perf_counter() - t1) * 1000.0
        return result, decode_ms, step_ms, self._buffer_seq(sample)

    def pull(self, timeout_ms: int = 500, process=None):
        """从相机管道取一帧。没有帧时返回 None。"""
        t0 = time.perf_counter()
        sample = self.sink.emit("try-pull-sample", int(timeout_ms) * Gst.MSECOND)
        wait_ms = (time.perf_counter() - t0) * 1000.0
        if sample is None:
            return None
        t1 = time.perf_counter()
        result = self._use(sample, process)
        step_ms = (time.perf_counter() - t1) * 1000.0
        return result, wait_ms, step_ms, self._buffer_seq(sample)

    def pull_jpeg(self, branch: str, timeout_ms: int = 200) -> tuple[bytes, int] | None:
        """录像支路的 JPEG。返回字节和采集序号，没有帧时返回 None。"""
        sink = self.sink_record if branch == "record" else None
        if sink is None:
            return None
        sample = sink.emit("try-pull-sample", int(timeout_ms) * Gst.MSECOND)
        if sample is None:
            return None
        buf = sample.get_buffer()
        if buf is None:
            return None
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            data = bytes(info.data)
        finally:
            buf.unmap(info)
        return data, self._buffer_seq(sample)

    def pull_display(self, timeout_ms: int = 200):
        """VIC 转好的 BGRx。拷成 BGR 后返回，没有帧时返回 None。"""
        sink = self.sink_display
        if sink is None:
            return None
        sample = sink.emit("try-pull-sample", int(timeout_ms) * Gst.MSECOND)
        if sample is None:
            return None
        buf = sample.get_buffer()
        caps = sample.get_caps()
        if buf is None or caps is None or caps.get_size() < 1:
            return None
        st = caps.get_structure(0)
        width = int(st.get_value("width"))
        height = int(st.get_value("height"))
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            stride = width * 4
            try:
                gi.require_version("GstVideo", "1.0")
                from gi.repository import GstVideo

                meta = GstVideo.buffer_get_video_meta(buf)
                if meta is not None and int(meta.stride[0]) >= stride:
                    stride = int(meta.stride[0])
            except Exception:
                pass
            if stride < width * 4 or info.size < stride * height:
                raise RuntimeError(f"BGRx 步长不对 stride={stride} size={info.size} {width}x{height}")
            raw = np.frombuffer(info.data, dtype=np.uint8, count=stride * height)
            view = raw.reshape(height, stride // 4, 4)
            frame = np.ascontiguousarray(view[:, :width, :3])
        finally:
            buf.unmap(info)
        return frame, self._buffer_seq(sample)


def jpeg_stream(hw: NvjpgEyes) -> NvjpgStream:
    pipeline = (
        "appsrc name=src is-live=true format=bytes block=false max-bytes=8388608 "
        "caps=image/jpeg,width=3840,height=1080,framerate=60/1 ! "
        "jpegparse ! nvv4l2decoder name=dec mjpeg=1 enable-max-performance=1 ! "
        "appsink name=sink emit-signals=false sync=false max-buffers=2 drop=false"
    )
    return NvjpgStream(hw, pipeline)


def _even(n: int) -> int:
    v = int(n)
    if v <= 2:
        return 2
    return v if v % 2 == 0 else v - 1


def left_eye_display_size(width: int, height: int, mode: str) -> tuple[int, int, int, int]:
    """左眼裁切后再转正，按单眼原图像素输出。3840×1080 顺时针转正是 1080×1920。

    返回 (eye_w, flip, out_w, out_h)。flip 与 nvvidconv 一致：3 顺时针，1 逆时针。
    """
    eye_w = max(2, int(width) // 2)
    eye_h = max(2, int(height))
    if mode == "cw90":
        flip = 3
        upright_w, upright_h = eye_h, eye_w
    elif mode == "ccw90":
        flip = 1
        upright_w, upright_h = eye_h, eye_w
    else:
        flip = 0
        upright_w, upright_h = eye_w, eye_h
    return eye_w, flip, _even(upright_w), _even(upright_h)


def device_stream(
    hw: NvjpgEyes,
    device: str,
    width: int,
    height: int,
    fps: int,
    mode: str = "cw90",
) -> NvjpgStream:
    """MJPEG tee 给录像。同一路 NVJPG 解完再 tee：前处理留 Y42B，显示只出左眼。"""
    sink = "emit-signals=false sync=false async=false enable-last-sample=false max-buffers=1 drop=true"
    eye_w, flip, show_w, show_h = left_eye_display_size(width, height, mode)
    pipeline = (
        f"v4l2src device={device} io-mode=2 ! "
        f"image/jpeg,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
        "tee name=mjpeg_tee "
        "mjpeg_tee. ! queue name=rec_q leaky=downstream max-size-buffers=2 "
        "max-size-bytes=0 max-size-time=0 ! "
        f"appsink name=sink_record {sink} "
        "mjpeg_tee. ! queue name=live_q leaky=downstream max-size-buffers=1 "
        "max-size-bytes=0 max-size-time=0 ! "
        "jpegparse ! nvv4l2decoder name=dec mjpeg=1 enable-max-performance=1 num-extra-surfaces=4 ! "
        "tee name=dec_tee "
        "dec_tee. ! queue name=prep_q leaky=downstream max-size-buffers=1 "
        "max-size-bytes=0 max-size-time=0 ! "
        "video/x-raw(memory:NVMM) ! "
        f"appsink name=sink {sink} "
        "dec_tee. ! queue name=disp_q leaky=downstream max-size-buffers=1 "
        "max-size-bytes=0 max-size-time=0 ! "
        f"nvvidconv name=disp_conv compute-hw=2 flip-method={flip} "
        f"left=0 top=0 right={eye_w} bottom={int(height)} ! "
        f"video/x-raw,width={show_w},height={show_h},format=BGRx ! "
        f"appsink name=sink_display {sink}"
    )
    return NvjpgStream(hw, pipeline)
