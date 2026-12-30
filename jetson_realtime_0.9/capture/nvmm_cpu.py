"""CPU 就地读 NVMM 4:2:2，写出左右眼 640 RGB。"""

from __future__ import annotations

import ctypes

import numpy as np

from capture.letterbox422 import LetterboxGeometry, parse_rotate_mode, rotate_mode_code
from capture.repo import repo_root

_SO = repo_root() / "build" / "libnvmm_cpu.so"


class _Box(ctypes.Structure):
    _fields_ = [
        ("full_w", ctypes.c_int),
        ("full_h", ctypes.c_int),
        ("src_w", ctypes.c_int),
        ("src_h", ctypes.c_int),
        ("dst", ctypes.c_int),
        ("unpad_w", ctypes.c_int),
        ("unpad_h", ctypes.c_int),
        ("pad_left", ctypes.c_int),
        ("pad_top", ctypes.c_int),
        ("scale", ctypes.c_double),
    ]


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        if not _SO.is_file():
            raise FileNotFoundError(f"还没编译 {_SO}，在本目录执行 make")
        lib = ctypes.CDLL(str(_SO))
        lib.route2_nvmm_cpu_letterbox.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_Box),
        ]
        lib.route2_nvmm_cpu_letterbox.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def letterbox_gst(gst_buffer_ptr: int, mode: str, dst: int, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, LetterboxGeometry, int, int]:
    """把这一帧写成调用方给的两块 dst×dst RGB。返回左右图、几何、整幅宽高。"""
    mode = parse_rotate_mode(mode)
    if left.shape != (dst, dst, 3) or right.shape != (dst, dst, 3):
        raise ValueError("输出缓冲尺寸不对")
    if not left.flags.c_contiguous or not right.flags.c_contiguous:
        raise ValueError("输出缓冲必须紧凑")
    info = _Box()
    rc = _lib().route2_nvmm_cpu_letterbox(
        ctypes.c_void_p(int(gst_buffer_ptr)),
        rotate_mode_code(mode),
        int(dst),
        left.ctypes.data_as(ctypes.c_void_p),
        right.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(info),
    )
    if rc != 0:
        raise RuntimeError(f"CPU letterbox 失败 rc={rc}")
    geometry = LetterboxGeometry(
        src_w=int(info.src_w),
        src_h=int(info.src_h),
        dst_w=int(info.dst),
        dst_h=int(info.dst),
        scale=float(info.scale),
        unpad_w=int(info.unpad_w),
        unpad_h=int(info.unpad_h),
        pad_left=int(info.pad_left),
        pad_top=int(info.pad_top),
    )
    return left, right, geometry, int(info.full_w), int(info.full_h)
