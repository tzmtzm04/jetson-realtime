"""调用 NVJPG + VIC 裁眼库。一个上下文只在解码线程里用。"""

from __future__ import annotations

import ctypes

import numpy as np

from capture.repo import repo_root

_SO = repo_root() / "build" / "libnvjpg_vic_eyes.so"


class NvjpgEyes:
    def __init__(self, still: bool = True) -> None:
        if not _SO.is_file():
            raise FileNotFoundError(f"还没编译 {_SO}，在本目录执行 make")
        self._lib = ctypes.CDLL(str(_SO))
        self._lib.route2_nvjpg_open.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.route2_nvjpg_open.restype = ctypes.c_int
        self._lib.route2_vic_open.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.route2_vic_open.restype = ctypes.c_int
        self._lib.route2_nvjpg_close.argtypes = [ctypes.c_void_p]
        self._lib.route2_nvjpg_close.restype = None
        self._lib.route2_nvjpg_crop_eyes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.route2_nvjpg_crop_eyes.restype = ctypes.c_int
        self._lib.route2_vic_crop_gst_buffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.route2_vic_crop_gst_buffer.restype = ctypes.c_int
        ctx = ctypes.c_void_p()
        opener = self._lib.route2_nvjpg_open if still else self._lib.route2_vic_open
        rc = opener(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            raise RuntimeError(f"VIC 打开失败 rc={rc}")
        self._ctx = ctx

    def close(self) -> None:
        ctx = getattr(self, "_ctx", None)
        if ctx is not None and ctx.value:
            self._lib.route2_nvjpg_close(ctx)
            ctx.value = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def crop(self, jpeg: bytes, y_cap: int, c_cap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        left_y = np.empty(y_cap, np.uint8)
        left_cb = np.empty(c_cap, np.uint8)
        left_cr = np.empty(c_cap, np.uint8)
        right_y = np.empty(y_cap, np.uint8)
        right_cb = np.empty(c_cap, np.uint8)
        right_cr = np.empty(c_cap, np.uint8)
        full_w = ctypes.c_int()
        full_h = ctypes.c_int()
        buf = (ctypes.c_uint8 * len(jpeg)).from_buffer_copy(jpeg)
        rc = self._lib.route2_nvjpg_crop_eyes(
            self._ctx,
            ctypes.cast(buf, ctypes.c_void_p),
            len(jpeg),
            left_y.ctypes.data_as(ctypes.c_void_p),
            left_cb.ctypes.data_as(ctypes.c_void_p),
            left_cr.ctypes.data_as(ctypes.c_void_p),
            right_y.ctypes.data_as(ctypes.c_void_p),
            right_cb.ctypes.data_as(ctypes.c_void_p),
            right_cr.ctypes.data_as(ctypes.c_void_p),
            int(y_cap),
            int(c_cap),
            ctypes.byref(full_w),
            ctypes.byref(full_h),
        )
        if rc != 0:
            raise RuntimeError(f"NVJPG 裁眼失败 rc={rc} size={full_w.value}x{full_h.value}")
        return self._views(left_y, left_cb, left_cr, right_y, right_cb, right_cr, full_w, full_h)

    def crop_gst(self, gst_buffer_ptr: int, y_cap: int, c_cap: int):
        left_y = np.empty(y_cap, np.uint8)
        left_cb = np.empty(c_cap, np.uint8)
        left_cr = np.empty(c_cap, np.uint8)
        right_y = np.empty(y_cap, np.uint8)
        right_cb = np.empty(c_cap, np.uint8)
        right_cr = np.empty(c_cap, np.uint8)
        full_w = ctypes.c_int()
        full_h = ctypes.c_int()
        rc = self._lib.route2_vic_crop_gst_buffer(
            self._ctx,
            ctypes.c_void_p(gst_buffer_ptr),
            left_y.ctypes.data_as(ctypes.c_void_p),
            left_cb.ctypes.data_as(ctypes.c_void_p),
            left_cr.ctypes.data_as(ctypes.c_void_p),
            right_y.ctypes.data_as(ctypes.c_void_p),
            right_cb.ctypes.data_as(ctypes.c_void_p),
            right_cr.ctypes.data_as(ctypes.c_void_p),
            int(y_cap),
            int(c_cap),
            ctypes.byref(full_w),
            ctypes.byref(full_h),
        )
        if rc != 0:
            raise RuntimeError(f"VIC 裁眼失败 rc={rc} size={full_w.value}x{full_h.value}")
        return self._views(left_y, left_cb, left_cr, right_y, right_cb, right_cr, full_w, full_h)

    def _views(self, left_y, left_cb, left_cr, right_y, right_cb, right_cr, full_w, full_h):
        w = int(full_w.value)
        h = int(full_h.value)
        eye_w = w // 2
        y_n = h * eye_w
        c_n = h * (eye_w // 2)
        return (
            left_y[:y_n].reshape(h, eye_w),
            left_cb[:c_n].reshape(h, eye_w // 2),
            left_cr[:c_n].reshape(h, eye_w // 2),
            right_y[:y_n].reshape(h, eye_w),
            right_cb[:c_n].reshape(h, eye_w // 2),
            right_cr[:c_n].reshape(h, eye_w // 2),
            w,
            h,
        )
