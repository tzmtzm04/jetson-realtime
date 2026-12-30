"""一帧 JPEG 走完新采集路径，得到左右眼 640 RGB。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from capture.letterbox422 import LetterboxGeometry, parse_rotate_mode
from capture.nvjpg import NvjpgEyes
from capture.nvmm_cpu import letterbox_gst
from capture.stream import device_stream, jpeg_stream


@dataclass
class EyeFrame:
    rgb: np.ndarray
    geometry: LetterboxGeometry


@dataclass
class CaptureFrame:
    full_w: int
    full_h: int
    left: EyeFrame
    right: EyeFrame
    decode_ms: float
    crop_ms: float
    color_ms: float
    warp_ms: float

    @property
    def nvjpg_ms(self) -> float:
        return self.decode_ms + self.crop_ms

    @property
    def letterbox_ms(self) -> float:
        return self.color_ms + self.warp_ms


class CaptureFlow:
    """解码线程持有一个。CPU 在这一帧的 NVMM 缓冲释放前就地读完。"""

    def __init__(self, mode: str = "cw90", dst: int = 640) -> None:
        self.mode = parse_rotate_mode(mode)
        self.dst = int(dst)
        self._hw = NvjpgEyes(still=False)
        self._stream = None
        self._device = None

    def close(self) -> None:
        stream = getattr(self, "_stream", None)
        if stream is not None:
            stream.close()
            self._stream = None
        device = getattr(self, "_device", None)
        if device is not None:
            device.close()
            self._device = None
        self._hw.close()

    def _jpeg_stream(self):
        if self._stream is None:
            self._stream = jpeg_stream(self._hw)
        return self._stream

    def frame(self, jpeg: bytes) -> CaptureFrame:
        out, decode_ms, gpu_ms, _seq = self._jpeg_stream().push(jpeg, self._letterbox)
        return self._pack(out, decode_ms, gpu_ms)

    def open_device(self, device: str, width: int = 3840, height: int = 1080, fps: int = 60) -> None:
        if self._device is not None:
            return
        self._device = device_stream(self._hw, device, width, height, fps, self.mode)

    def pull_device(self, timeout_ms: int = 500) -> CaptureFrame | None:
        if self._device is None:
            raise RuntimeError("还没有打开相机")
        got = self._device.pull(timeout_ms, self._letterbox)
        if got is None:
            return None
        out, wait_ms, gpu_ms, _seq = got
        return self._pack(out, wait_ms, gpu_ms)

    def pull_device_into(self, left: np.ndarray, right: np.ndarray, timeout_ms: int = 500):
        """letterbox 直接写进调用方的两块 RGB。没有帧时返回 None。"""
        if self._device is None:
            raise RuntimeError("还没有打开相机")

        def read_nvmm(ptr: int):
            return letterbox_gst(ptr, self.mode, self.dst, left, right)

        got = self._device.pull(timeout_ms, read_nvmm)
        if got is None:
            return None
        _left, _right, geo, full_w, full_h = got[0]
        return float(got[1]), float(got[2]), geo, int(full_w), int(full_h), int(got[3])

    def pull_jpeg(self, branch: str, timeout_ms: int = 200) -> tuple[bytes, int] | None:
        """录像支路的 JPEG。没有这路、或这一拍没有帧时返回 None。"""
        device = getattr(self, "_device", None)
        if device is None:
            return None
        return device.pull_jpeg(branch, timeout_ms)

    def pull_display(self, timeout_ms: int = 200):
        """VIC 播放图，BGR。没有帧时返回 None。"""
        device = getattr(self, "_device", None)
        if device is None:
            return None
        return device.pull_display(timeout_ms)

    def _letterbox(self, ptr: int):
        dst = self.dst
        left = np.empty((dst, dst, 3), np.uint8)
        right = np.empty((dst, dst, 3), np.uint8)
        return letterbox_gst(ptr, self.mode, dst, left, right)

    def _pack(self, out, decode_ms: float, gpu_ms: float) -> CaptureFrame:
        left, right, geo, full_w, full_h = out
        return CaptureFrame(
            full_w=full_w,
            full_h=full_h,
            left=EyeFrame(left, geo),
            right=EyeFrame(right, geo),
            decode_ms=decode_ms,
            crop_ms=0.0,
            color_ms=gpu_ms,
            warp_ms=0.0,
        )
