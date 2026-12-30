"""裁好的 4:2:2 平面用 C 铺色度并转成 RGB。公式与 libjpeg 相同。"""

from __future__ import annotations

import ctypes

import numpy as np

from capture.repo import repo_root

_SO = repo_root() / "build" / "libyuv422_rgb.so"
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if not _SO.is_file():
        raise FileNotFoundError(f"还没编译 {_SO}，在本目录执行 make")
    lib = ctypes.CDLL(str(_SO))
    lib.route2_yuv422_to_rgb.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.route2_yuv422_to_rgb.restype = ctypes.c_int
    lib.route2_yuv422_to_rgb_pair.argtypes = [ctypes.c_void_p, ctypes.c_int] * 8 + [
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.route2_yuv422_to_rgb_pair.restype = ctypes.c_int
    _lib = lib
    return lib


def yuv422_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """y 是 (H, W)，cb/cr 是 (H, W/2)，都是 uint8。返回打包 RGB。"""
    y = np.ascontiguousarray(y)
    cb = np.ascontiguousarray(cb)
    cr = np.ascontiguousarray(cr)
    if y.dtype != np.uint8 or y.ndim != 2:
        raise ValueError(f"Y 须是二维 uint8，收到 {y.dtype} {y.shape}")
    height, width = y.shape
    if cb.shape != (height, width // 2) or cr.shape != (height, width // 2):
        raise ValueError(f"色度尺寸不对 y={y.shape} cb={cb.shape} cr={cr.shape}")
    rgb = np.empty((height, width, 3), np.uint8)
    rc = _load().route2_yuv422_to_rgb(
        y.ctypes.data_as(ctypes.c_void_p),
        int(y.strides[0]),
        cb.ctypes.data_as(ctypes.c_void_p),
        int(cb.strides[0]),
        cr.ctypes.data_as(ctypes.c_void_p),
        int(cr.strides[0]),
        rgb.ctypes.data_as(ctypes.c_void_p),
        int(rgb.strides[0]),
        int(width),
        int(height),
    )
    if rc != 0:
        raise RuntimeError(f"yuv422 转 RGB 失败 rc={rc}")
    return rgb


def _ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.c_void_p), int(arr.strides[0])


def yuv422_to_rgb_pair(
    y0: np.ndarray,
    cb0: np.ndarray,
    cr0: np.ndarray,
    y1: np.ndarray,
    cb1: np.ndarray,
    cr1: np.ndarray,
    rgb0: np.ndarray,
    rgb1: np.ndarray,
) -> None:
    """两只眼同时转 RGB，结果写入已经分配好的 rgb0、rgb1。"""
    y0 = np.ascontiguousarray(y0)
    cb0 = np.ascontiguousarray(cb0)
    cr0 = np.ascontiguousarray(cr0)
    y1 = np.ascontiguousarray(y1)
    cb1 = np.ascontiguousarray(cb1)
    cr1 = np.ascontiguousarray(cr1)
    height, width = y0.shape
    rc = _load().route2_yuv422_to_rgb_pair(
        *_ptr(y0),
        *_ptr(cb0),
        *_ptr(cr0),
        rgb0.ctypes.data_as(ctypes.c_void_p),
        int(rgb0.strides[0]),
        *_ptr(y1),
        *_ptr(cb1),
        *_ptr(cr1),
        rgb1.ctypes.data_as(ctypes.c_void_p),
        int(rgb1.strides[0]),
        int(width),
        int(height),
    )
    if rc != 0:
        raise RuntimeError(f"yuv422 双眼转 RGB 失败 rc={rc}")
